package darkroom;

import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Base64;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.regex.Pattern;

import org.jboss.logging.Logger;

import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import io.quarkus.runtime.Quarkus;
import io.quarkus.runtime.StartupEvent;
import io.smallrye.mutiny.Multi;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.event.Observes;
import jakarta.ws.rs.ForbiddenException;
import jakarta.ws.rs.GET;
import jakarta.ws.rs.HeaderParam;
import jakarta.ws.rs.NotFoundException;
import jakarta.ws.rs.POST;
import jakarta.ws.rs.PathParam;
import jakarta.ws.rs.Produces;
import jakarta.ws.rs.core.MediaType;

/** One picture after another. The networks take turns on the GPU, since they do not fit together in 8 GB. */
@ApplicationScoped
@jakarta.ws.rs.Path("/api")
public class Studio {

    private static final Logger LOG = Logger.getLogger("Darkroom");
    private static final Path GALLERY = Path.of(System.getProperty("gallery", System.getProperty("user.home") + "/Pictures/darkroom/made"));
    private static final Pattern REFUSED = Pattern.compile("\\b(nude|nudes|naked|nsfw|porn\\w*|sex|sexy|sexual\\w*|erotic\\w*|topless|hentai|genital\\w*|lingerie|undress\\w*)\\b", Pattern.CASE_INSENSITIVE);

    private static final String GPU = gpu();

    /** The name of the NVIDIA GPU as the driver tells it, or of the chip of a Mac, or nothing. */
    private static String gpu() {
        if (Mac.HERE) {
            return Mac.chip();
        }
        if (Windows.HERE) {
            return Windows.card();
        }
        try (var cards = java.nio.file.Files.newDirectoryStream(Path.of("/proc/driver/nvidia/gpus"))) {
            for (Path card : cards) {
                for (String line : java.nio.file.Files.readAllLines(card.resolve("information"))) {
                    if (line.startsWith("Model:")) {
                        return line.substring(6).strip();
                    }
                }
            }
        } catch (IOException e) {
            // no such driver: the page just says GPU
        }
        return "";
    }

    /**
     * @param shape  wide, tall or square, as in {@link Frame}
     * @param from   an earlier picture to change
     * @param larger whether to print that picture again at 1024 x 1024, with its own words
     * @param count  how many drafts to make, with seeds that follow each other
     * @param painter who paints, as in {@link Artist}; FLUX.2 does what the others cannot, also with their pictures
     * @param agreed whether you agree to {@link Artist#licence}, which is asked before the download
     * @param id     any text that is new for each order, to stop it by
     * @param to     another picture of the same size, to paint the ones between it and the earlier one, as in {@link Morph}
     * @param mask   the part of the earlier picture to paint anew, as in {@link Repaint}; the rest stays as it is. Without words, what is there goes away
     */
    public record Order(String prompt, Integer size, String shape, Long seed, String from, Boolean larger, Integer count, String painter, Boolean agreed, String id, String mask, String to) {
    }

    /** What the thread of the GPU does for an order. */
    private record Job(String prompt, float[] earlier, Frame before, String from, boolean larger, Frame frame, long seed, int count, Artist artist, String id, float[] share, String to, Repaint.Window window) {
    }

    /** What the page hears: a stage, a rough picture, or the name of the finished one. */
    public record News(String stage, int step, double seconds, String preview, String file, long seed, String problem, int draft) {

        News(String stage, int step, double seconds, String preview, String file, long seed, String problem) {
            this(stage, step, seconds, preview, file, seed, problem, 0);
        }
    }

    /** Whether this computer can make a thing in 3D: {@link Together} is only written for GPUs of NVIDIA. */
    private static final boolean SCULPTS = !Mac.HERE && !GPU.isEmpty();

    /**
     * What the page asks for until it may paint.
     *
     * @param sculpts whether there is "Make it 3D"
     */
    public record Status(boolean ready, String text, String problem, String gpu, boolean sculpts) {

        Status(boolean ready, String text, String problem) {
            this(ready, text, problem, GPU, SCULPTS);
        }
    }

    private final Monitor monitor;

    Studio(Monitor monitor) {
        this.monitor = monitor;
        monitor.pictures(waiting);
    }

    private volatile Status status = new Status(false, "Starting", "");

    void start(@Observes StartupEvent event) {
        Thread.ofPlatform().name("downloads").daemon().start(() -> {
            try {
                String missing = Needs.missing();
                if (!missing.isEmpty()) {
                    LOG.error(missing);
                    status = new Status(false, "", missing);
                    return;
                }
                download();
                status = new Status(true, "", "");
            } catch (IOException | InterruptedException e) {
                LOG.error("No download", e);
                status = new Status(false, "", "The download failed: " + e.getMessage() + ". Start Darkroom again to continue it.");
            }
        });
    }

    private void download() throws IOException, InterruptedException {
        long all = Files.TO_PAINT.stream().mapToLong(Files::size).sum();
        long done = 0;
        long[] start = {0, 0};
        for (Files file : Files.TO_PAINT) {
            long before = done;
            file.get(part -> {
                long now = System.nanoTime();
                long have = before + (long) (part * file.size());
                if (start[0] == 0) {
                    start[0] = now;
                    start[1] = have;
                }
                double seconds = (now - start[0]) / 1e9;
                double left = (all - have) * seconds / Math.max(1, have - start[1]);
                String time = seconds < 5 ? "" : left < 90 ? ", about a minute left" : ", about " + Math.round(left / 60) + " minutes left";
                status = new Status(false, String.format(java.util.Locale.ROOT, "Downloading the networks, only this once: %.1f of %.1f GB%s", have / 1e9, all / 1e9, time), "");
            });
            done += file.size();
        }
    }

    @GET
    @jakarta.ws.rs.Path("status")
    @Produces(MediaType.APPLICATION_JSON)
    public Status status() {
        return status;
    }

    private final ExecutorService gpu = Executors.newSingleThreadExecutor(Thread.ofPlatform().name("gpu").daemon().factory());
    private final Map<String, Artist.Thoughts> prompts = new ConcurrentHashMap<>();
    private final AtomicLong waiting = new AtomicLong();

    @POST
    @jakarta.ws.rs.Path("paint")
    @Produces("application/x-ndjson")
    public Multi<News> paint(Order order) {
        boolean larger = Boolean.TRUE.equals(order.larger());
        String words = order.prompt() == null ? "" : order.prompt().strip();
        int size = Math.clamp(order.size() == null ? 1024 : order.size(), 256, 1024) / 256 * 256;
        Frame frame = Frame.of(size, order.shape());
        Frame before = null;
        float[] earlier;
        try {
            earlier = order.from() == null ? null : patches(order.from());
            if (earlier != null) {
                before = Print.made(GALLERY.resolve(order.from())).frame();
                frame = larger ? before.large() : before;
            }
            if (larger && earlier != null && words.isEmpty()) {
                words = java.nio.file.Files.readString(wordsOf(order.from()));
            }
        } catch (IOException e) {
            return Multi.createFrom().item(problem("This picture cannot be changed: Darkroom no longer has its patches."));
        }
        float[] share = order.mask() == null || earlier == null || larger ? null : Repaint.share(order.mask(), frame);
        if (order.mask() != null && share == null) {
            return Multi.createFrom().item(problem("Mark the part of the picture that is to be painted again."));
        }
        if (share != null && words.isEmpty()) {
            words = Repaint.NOTHING;
        }
        if (order.to() != null) {
            try {
                if (earlier == null || order.to().equals(order.from()) || !Print.made(GALLERY.resolve(named(order.to()) ? order.to() : "")).frame().equals(before) || patches(order.to()).length != earlier.length) {
                    return Multi.createFrom().item(problem("A film needs two different pictures of the same size and shape."));
                }
                words = first(order.from());
            } catch (IOException e) {
                return Multi.createFrom().item(problem("Darkroom no longer has the patches of these pictures."));
            }
        }
        String prompt = words;
        long seed = order.seed() == null ? new Random().nextInt(1_000_000) : order.seed();
        Artist artist = Artist.of(order.painter());
        if (earlier != null && (!artist.changes || larger || share != null || order.to() != null)) {
            artist = Artist.FLUX_2;
        }
        if (!artist.licence.isEmpty() && !Boolean.TRUE.equals(order.agreed()) && !artist.files.stream().allMatch(Files::there)) {
            return Multi.createFrom().item(problem("Agree to the " + artist.licence + " first."));
        }
        int count = Math.clamp(order.count() == null ? 1 : order.count(), 1, 4);
        var job = new Job(prompt, earlier, before, order.from(), larger, frame, seed, earlier == null ? count : 1, artist, order.id(), share, order.to(), share == null ? null : Repaint.window(share, frame));
        if (prompt.isEmpty() || prompt.length() > 1500) {
            return Multi.createFrom().item(problem("Describe the picture in up to 1500 letters."));
        }
        if (refused(prompt)) {
            return Multi.createFrom().item(problem("Darkroom does not make sexual pictures."));
        }
        boolean small = artist == Artist.FLUX_2 && earlier == null && frame.patches() <= 32 * 32;
        double needed = frame.patches() <= 32 * 32 ? 4.0 : earlier != null && order.to() == null && job.window() == null && !JitnnRuntime.onCuda() ? 6.2 : 5.6;
        return queue(order.id(), seed, new Download(artist.network, artist.files), needed, small ? frame : null, tell -> work(job, tell));
    }

    /**
     * @param from  the picture to make larger
     * @param times 2 or 4
     * @param id    as in {@link Order}
     */
    public record Larger(String from, int times, String id) {
    }

    /** Makes a finished picture larger, with finer detail. The result keeps no patches, so it cannot be changed. */
    @POST
    @jakarta.ws.rs.Path("enlarge")
    @Produces("application/x-ndjson")
    public Multi<News> enlarge(Larger order) {
        Print.Made made;
        try {
            if (order.from() == null || !named(order.from()) || !java.nio.file.Files.exists(GALLERY.resolve(order.from()))) {
                throw new IOException("not a picture");
            }
            made = Print.made(GALLERY.resolve(order.from()));
        } catch (IOException e) {
            return Multi.createFrom().item(problem("This picture is not in the gallery."));
        }
        if (order.times() != 2 && order.times() != 4 || !Enlargement.fits(made.frame().height(), made.frame().width(), order.times())) {
            return Multi.createFrom().item(problem("This picture cannot be made that large."));
        }
        double needed = Enlargement.fits(made.frame().height(), made.frame().width(), 2 * order.times()) ? 4.0 : 5.6;
        return queue(order.id(), made.seed(), new Download("the enlarger", Files.TO_ENLARGE), needed, null, tell -> enlarge(order, made, tell));
    }

    private void enlarge(Larger order, Print.Made made, Consumer<News> tell) throws IOException {
        long start = System.nanoTime();
        BufferedImage picture = javax.imageio.ImageIO.read(GALLERY.resolve(order.from()).toFile());
        BufferedImage large = new Enlargement(Files.ENLARGER.path(), Files.SCANNER.path()).enlarge(picture, order.times(),
                (stage, share) -> tell.accept(new News(stage, (int) (share * 6), since(start), null, null, made.seed(), null)));
        String name = System.currentTimeMillis() + "-" + made.seed() + ".png";
        Print.write(large, GALLERY.resolve(name), Story.of(made).words() + " (an enlargement of " + order.from() + ")", made.seed(),
                made.artist().network + ", enlarged with Kandinsky ImageSR 2.0 Flash");
        System.gc(); // the weights lie outside the heap, and go when the collector finds that nobody holds them
        monitor.took("enlarge", "jitNN", "GPU", System.nanoTime() - start);
        tell.accept(new News("Done", 6, since(start), null, name, made.seed(), null));
        LOG.infof("%d x %d from %s in %.1f s", large.getWidth(), large.getHeight(), order.from(), since(start));
    }

    /**
     * @param from   the picture whose thing is to stand in space
     * @param seed   another one gives another back, which nobody has seen; 1 if it is missing
     * @param agreed whether you agree to the licence of DINOv3, which is asked before the download
     * @param id     as in {@link Order}
     */
    public record Solid(String from, Long seed, Boolean agreed, String id) {
    }

    /** Takes the main thing out of a picture and makes it in space, so that you can walk around it. */
    @POST
    @jakarta.ws.rs.Path("object")
    @Produces("application/x-ndjson")
    public Multi<News> object(Solid order) {
        float[] earlier;
        Frame frame;
        try {
            earlier = patches(String.valueOf(order.from()));
            frame = Print.made(GALLERY.resolve(order.from())).frame();
        } catch (IOException e) {
            return Multi.createFrom().item(problem("This picture cannot stand in space: Darkroom no longer has its patches."));
        }
        if (!SCULPTS) {
            return Multi.createFrom().item(problem("Make it 3D needs a GPU of NVIDIA."));
        }
        if (!Boolean.TRUE.equals(order.agreed()) && !Files.TO_SCULPT.stream().allMatch(Files::there)) {
            return Multi.createFrom().item(problem("Agree to the DINOv3 License first."));
        }
        long seed = order.seed() == null ? 1 : order.seed();
        return queue(order.id(), seed, new Download("the sculptor", Files.TO_SCULPT), 6.2, null, tell -> object(order.from(), seed, earlier, frame, tell));
    }

    private void object(String from, long seed, float[] earlier, Frame frame, Consumer<News> tell) throws IOException {
        long start = System.nanoTime();
        Tensor words = read(Cutout.WORDS, Artist.FLUX_2, seed, tell).onGpu();
        Tensor before = Tensor.persistent(Tensor.of(earlier, 1, frame.patches(), Painter.CHANNELS));
        float[] painted;
        try {
            painted = paint(new Job(Cutout.WORDS, earlier, frame, from, false, frame, seed, 1, Artist.FLUX_2, null, null, null, null), 0, words, before, start,
                    news -> tell.accept(new News("Cutting out", news.step(), news.seconds(), news.preview(), null, seed, null)));
        } finally {
            words.release();
            before.release();
        }
        Gpu.clear();
        float[] colours = new Developer(Files.DEVELOPER.path()).develop(painted, frame.rows(), frame.cols());
        for (int i = 0; i < colours.length; i++) {
            colours[i] = Math.clamp((colours[i] + 1) / 2, 0f, 1f);
        }
        var thing = Cutout.cut(colours, frame.height(), frame.width());
        if (thing == null) {
            tell.accept(problem("Darkroom found no single thing in this picture. It works best with one animal, person or object that is wholly visible."));
            return;
        }
        long sculpting = System.nanoTime();
        byte[] spots = Statue.make(thing.colours(), Cutout.SIDE, Sculptor.STEPS, seed, (stage, step) -> tell.accept(new News(switch (stage) {
            case LOOKING -> "Looking at it";
            case SCULPTING -> "Sculpting";
            case CASTING -> "Casting";
        }, step, since(start), null, null, seed, null)));
        monitor.took("sculpt", "jitNN", "GPU", System.nanoTime() - sculpting);
        java.nio.file.Files.createDirectories(objectOf(from).getParent());
        java.nio.file.Files.writeString(boxOf(from), String.join(" ", java.util.Arrays.stream(thing.box()).mapToObj(String::valueOf).toList()));
        Path part = java.nio.file.Files.createTempFile(objectOf(from).getParent(), "object", ".part");
        java.nio.file.Files.write(part, spots);
        java.nio.file.Files.move(part, objectOf(from), java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        System.gc(); // as in enlarge
        tell.accept(new News("Done", Sculptor.STEPS, since(start), null, from, seed, null));
        LOG.infof("%d spots from %s in %.1f s", spots.length / Caster.BYTES, from, since(start));
    }

    private static Path objectOf(String name) {
        return GALLERY.resolve("objects").resolve(name.replace(".png", ".splat"));
    }

    /** Where the thing was in its picture. */
    private static Path boxOf(String name) {
        return GALLERY.resolve("objects").resolve(name.replace(".png", ".txt"));
    }

    /** The thing from a picture as a file of spots, which other viewers read too. */
    @GET
    @jakarta.ws.rs.Path("object/{name}")
    @Produces(MediaType.APPLICATION_OCTET_STREAM)
    public jakarta.ws.rs.core.Response object(@PathParam("name") String name) throws IOException {
        if (!named(name) || !java.nio.file.Files.exists(objectOf(name))) {
            throw new NotFoundException();
        }
        return jakarta.ws.rs.core.Response.ok(java.nio.file.Files.readAllBytes(objectOf(name))).header("X-Box", java.nio.file.Files.readString(boxOf(name))).build();
    }

    /** What the thread of the GPU does, telling the page how far it is. */
    private interface Work {

        void with(Consumer<News> tell) throws IOException;
    }

    /** Files that come when they are first needed, and what the page calls them. */
    private record Download(String name, java.util.List<Files> files) {
    }

    /**
     * Work for the GPU, which does one thing after another.
     *
     * @param id       to stop it by
     * @param download what must be there first
     * @param needed   how many GB of the GPU's memory must be free
     * @param small    the shape of a picture whose networks fit on the GPU together, or null
     */
    private Multi<News> queue(String id, long seed, Download download, double needed, Frame small, Work work) {
        if (closing.get()) {
            return Multi.createFrom().item(problem("Darkroom is closing."));
        }
        if (!status.ready()) {
            return Multi.createFrom().item(problem("The networks are not here yet."));
        }
        return Multi.createFrom().<News>emitter(emitter -> {
            BooleanSupplier stopped = () -> closing.get() || id != null && unwanted.contains(id);
            if (!download.files().stream().allMatch(Files::there)) {
                // other work can go on meanwhile
                Thread.ofPlatform().name("download").daemon().start(() -> {
                    fetch(download, () -> emitter.isCancelled() || stopped.getAsBoolean(), seed, emitter::emit);
                    unwanted.remove(String.valueOf(id));
                    emitter.complete();
                });
                return;
            }
            if (waiting.getAndIncrement() > 0) {
                emitter.emit(new News("Waiting for the picture before", 0, 0, null, null, seed, null));
            }
            gpu.execute(() -> {
                try {
                    if (!emitter.isCancelled()) {
                        Consumer<News> tell = news -> {
                            if (stopped.getAsBoolean()) {
                                throw new Stopped();
                            }
                            emitter.emit(news);
                        };
                        if (!Gpu.has(small)) {
                            Gpu.clear();
                            room(needed, seed, tell);
                            if (Gpu.fits(monitor.free(), System.getProperty("tornado.device.memory"))) {
                                Gpu.keep(small);
                            }
                        }
                        try {
                            work.with(tell);
                        } catch (Stopped e) {
                            throw e;
                        } catch (RuntimeException e) {
                            if (!full(e)) {
                                throw e;
                            }
                            LOG.warn("The GPU was full; trying once more");
                            forget();
                            room(needed, seed, tell);
                            work.with(tell);
                        }
                    }
                } catch (Stopped e) {
                    Gpu.clear(); // the networks stay in the memory of the host
                    emitter.emit(new News("Stopped", 0, 0, null, null, seed, null));
                } catch (Throwable e) {
                    LOG.error("No picture", e);
                    forget();
                    emitter.emit(problem(full(e) ? "The GPU has too little free memory. Close other programs that use it, or choose a smaller size." : "That did not work: " + e.getMessage()));
                } finally {
                    unwanted.remove(String.valueOf(id));
                    waiting.decrementAndGet();
                    emitter.complete();
                    clearLater();
                }
            });
        });
    }

    /** Other programs get their memory back when nobody has ordered a picture for a while. */
    private void clearLater() {
        long now = ++jobs;
        CompletableFuture.delayedExecutor(1, TimeUnit.MINUTES).execute(() -> {
            if (!closing.get()) {
                gpu.execute(() -> {
                    if (now == jobs) {
                        Gpu.clear();
                    }
                });
            }
        });
    }

    private long jobs; // only for the thread of the GPU

    /** Words that the page expects to be ordered soon, and who will paint, as in {@link Order}. */
    public record Soon(String prompt, String painter) {
    }

    private final AtomicBoolean ahead = new AtomicBoolean();

    /**
     * Reads words before a picture is ordered, so that the order can start with the painting. Only if the reader works on the GPU, and nothing
     * else is going on: it does without, rather than being in the way.
     */
    @POST
    @jakarta.ws.rs.Path("read")
    public void readAhead(Soon soon) {
        String prompt = soon == null || soon.prompt() == null ? "" : soon.prompt().strip();
        Artist wanted = Artist.of(soon == null ? null : soon.painter());
        if (prompt.isEmpty() || prompt.length() > 1500 || refused(prompt) || prompts.containsKey(wanted.key + " " + prompt) || !wanted.readsOnGpu || !wanted.files.stream().allMatch(Files::there) || !status.ready() || closing.get() || waiting.get() > 0
                || !ahead.compareAndSet(false, true)) {
            return;
        }
        gpu.execute(() -> {
            try {
                if (waiting.get() == 0 && !closing.get() && (networks == null || artist == wanted) && (Gpu.stays() || monitor.free() > 4.0 * (1 << 30))) {
                    read(prompt, wanted, 0, _ -> {
                    });
                }
            } catch (IOException | RuntimeException e) {
                LOG.warnf("Did not read ahead: %s", e.getMessage());
                forget();
            } finally {
                ahead.set(false);
            }
        });
    }

    private static void fetch(Download download, BooleanSupplier stopped, long seed, Consumer<News> tell) {
        try {
            long all = download.files().stream().mapToLong(Files::size).sum();
            long[] done = {0};
            for (Files file : download.files()) {
                file.get(part -> {
                    if (stopped.getAsBoolean()) {
                        throw new Stopped();
                    }
                    tell.accept(new News(String.format(java.util.Locale.ROOT, "Downloading %s, only this once: %.1f of %.1f GB", download.name(), (done[0] + part * file.size()) / 1e9, all / 1e9), 0, 0, null, null, seed, null));
                });
                done[0] += file.size();
            }
            tell.accept(new News("Downloaded", 0, 0, null, null, seed, null));
        } catch (Stopped e) {
            tell.accept(new News("Stopped", 0, 0, null, null, seed, null));
        } catch (Exception e) {
            LOG.error("No download", e);
            tell.accept(problem("The download failed: " + e.getMessage() + ". Try again to continue it."));
        }
    }

    @GET
    @jakarta.ws.rs.Path("picture/{name}")
    @Produces("image/png")
    public byte[] picture(@PathParam("name") String name) throws IOException {
        Path file = GALLERY.resolve(name);
        if (!name.matches("[0-9a-z-]+\\.png") || !java.nio.file.Files.exists(file)) {
            throw new NotFoundException();
        }
        return java.nio.file.Files.readAllBytes(file);
    }

    @GET
    @jakarta.ws.rs.Path("pictures")
    @Produces(MediaType.APPLICATION_JSON)
    public java.util.List<Picture> pictures(@jakarta.ws.rs.QueryParam("all") boolean all) throws IOException {
        java.nio.file.Files.createDirectories(GALLERY);
        var liked = liked();
        try (var files = java.nio.file.Files.list(GALLERY)) {
            return files.map(f -> f.getFileName().toString()).filter(f -> f.endsWith(".png")).sorted(java.util.Comparator.reverseOrder()).limit(all ? Long.MAX_VALUE : 24)
                    .map(name -> Picture.of(name, liked.contains(name))).toList();
        }
    }

    /**
     * @param words what the picture was made from
     * @param from  the picture before this one, if this is a change, a larger print or an enlargement of it
     * @param there whether that picture is still in the gallery
     */
    public record Story(String words, long seed, int width, int height, String from, boolean there, String painter) {

        private static final Pattern FROM = Pattern.compile("(.*) \\(an? (?:change|larger print|enlargement) of ([0-9a-z-]+\\.png)\\)", Pattern.DOTALL);

        static Story of(Print.Made made) {
            var from = FROM.matcher(made.words());
            return from.matches() ? new Story(from.group(1), made.seed(), made.frame().width(), made.frame().height(), from.group(2), java.nio.file.Files.exists(GALLERY.resolve(from.group(2))), made.artist().key)
                    : new Story(made.words(), made.seed(), made.frame().width(), made.frame().height(), null, false, made.artist().key);
        }
    }

    @GET
    @jakarta.ws.rs.Path("story/{name}")
    @Produces(MediaType.APPLICATION_JSON)
    public Story story(@PathParam("name") String name) throws IOException {
        if (!named(name) || !java.nio.file.Files.exists(GALLERY.resolve(name))) {
            throw new NotFoundException();
        }
        return Story.of(Print.made(GALLERY.resolve(name)));
    }

    /** A plain list of words; a local tool with a small conscience, not a safety system. */
    static boolean refused(String prompt) {
        return REFUSED.matcher(prompt).find();
    }

    /**
     * @param changeable whether its patches are there, so that it can be changed
     * @param small      whether a larger print of it can be made
     * @param from       the picture it was made from, if any
     * @param liked      whether it is one of the favourites
     * @param solid      whether its thing stands in space already
     */
    public record Picture(String name, boolean changeable, boolean small, String words, int width, int height, String from, boolean liked, boolean solid) {

        private static final Map<String, Story> KNOWN = new ConcurrentHashMap<>(); // a picture never changes

        static Picture of(String name, boolean liked) {
            boolean changeable = named(name) && java.nio.file.Files.exists(patchesOf(name));
            Story story = KNOWN.get(name);
            if (story == null) {
                try {
                    story = Story.of(Print.made(GALLERY.resolve(name)));
                    KNOWN.put(name, story);
                } catch (IOException | RuntimeException e) {
                    story = new Story("", 0, 0, 0, null, false, Artist.FLUX_2.key); // not one of ours, or still being written
                }
            }
            return new Picture(name, changeable, changeable && java.nio.file.Files.exists(wordsOf(name)) && patchesOf(name).toFile().length() < Frame.of(1024, "wide").patches() * Painter.CHANNELS * 4L,
                    story.words(), story.width(), story.height(), story.from(), liked, java.nio.file.Files.exists(objectOf(name)));
        }
    }

    private static final int SMALL = 256;

    /** A small copy of a picture, made when it is first asked for. */
    @GET
    @jakarta.ws.rs.Path("small/{name}")
    @Produces("image/png")
    public byte[] small(@PathParam("name") String name) throws IOException {
        Path file = GALLERY.resolve(name);
        if (!name.matches("[0-9a-z-]+\\.png") || !java.nio.file.Files.exists(file)) {
            throw new NotFoundException();
        }
        Path small = GALLERY.resolve("small").resolve(name);
        if (!java.nio.file.Files.exists(small)) {
            BufferedImage whole = javax.imageio.ImageIO.read(file.toFile());
            if (whole == null) {
                throw new NotFoundException();
            }
            java.nio.file.Files.createDirectories(small.getParent());
            Path part = java.nio.file.Files.createTempFile(small.getParent(), "small", ".part");
            javax.imageio.ImageIO.write(Print.smaller(whole, Math.max(1, Math.min(whole.getWidth(), whole.getHeight()) / SMALL)), "png", part.toFile());
            java.nio.file.Files.move(part, small, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        }
        return java.nio.file.Files.readAllBytes(small);
    }

    private static final Path LIKED = GALLERY.resolve("favourites.txt");

    private static java.util.Set<String> liked() throws IOException {
        return java.nio.file.Files.exists(LIKED) ? new java.util.TreeSet<>(java.nio.file.Files.readAllLines(LIKED)) : new java.util.TreeSet<>();
    }

    /** Makes a picture a favourite, or no longer one. */
    @POST
    @jakarta.ws.rs.Path("like/{name}/{yes}")
    public synchronized void like(@PathParam("name") String name, @PathParam("yes") boolean yes, @HeaderParam("X-Darkroom") String page) throws IOException {
        if (page == null) {
            throw new ForbiddenException(); // as in close
        }
        if (!name.matches("[0-9a-z-]+\\.png") || !java.nio.file.Files.exists(GALLERY.resolve(name))) {
            throw new NotFoundException();
        }
        var liked = liked();
        if (yes ? liked.add(name) : liked.remove(name)) {
            java.nio.file.Files.write(LIKED, liked);
        }
    }

    /** Who paints now, and the networks for that; null before the first picture and after a failure. */
    private Artist artist;
    private Artist.Networks networks;
    private Developer developer;

    /** The orders that the page no longer wants. Their work ends at the next thing it has to tell. */
    private final java.util.Set<String> unwanted = java.util.concurrent.ConcurrentHashMap.newKeySet();

    private static final class Stopped extends RuntimeException {

        Stopped() {
            super(null, null, false, false);
        }
    }

    @POST
    @jakarta.ws.rs.Path("stop/{id}")
    public void stop(@PathParam("id") String id) {
        unwanted.add(id);
    }

    private final AtomicBoolean closing = new AtomicBoolean(); // no way back

    /**
     * Ends the program, and with it everything it holds on the GPU and in memory. A picture in the making ends after the step it is at, so
     * that the GPU is not left in the middle of one.
     *
     * @param page set by Darkroom's own page. The browser does not let other websites send it, so they cannot close Darkroom.
     */
    @POST
    @jakarta.ws.rs.Path("close")
    public void close(@HeaderParam("X-Darkroom") String page) {
        if (page == null) {
            throw new ForbiddenException();
        }
        if (closing.getAndSet(true)) {
            return;
        }
        LOG.info("Closing");
        gpu.shutdown();
        Thread.ofPlatform().name("closing").daemon().start(() -> {
            try {
                Thread.sleep(300); // the page gets its answer first
                if (!gpu.awaitTermination(30, TimeUnit.SECONDS)) {
                    LOG.warn("The GPU is still at work; closing anyway");
                }
                Quarkus.asyncExit(0);
                Thread.sleep(10_000);
            } catch (InterruptedException e) {
                // then at once
            }
            Runtime.getRuntime().halt(0); // something held up the orderly end
        });
    }

    /** Two painters and their readers would fill 21 GB of the host's memory, so the one that is not wanted leaves. */
    private Artist.Networks networks(Artist wanted) {
        if (networks != null && artist != wanted) {
            forget();
            System.gc(); // the weights lie outside the heap, and go when the collector finds that nobody holds them
        }
        if (networks == null) {
            artist = wanted;
            networks = wanted.networks();
        }
        return networks;
    }

    /** After a failure, everything starts afresh. */
    private void forget() {
        if (networks != null) {
            networks.release();
        }
        networks = null;
        developer = null;
        Gpu.clear();
    }

    /** Waits up to a minute for other programs to leave the GPU, then lets the picture try. */
    private void room(double gigabytes, long seed, Consumer<News> tell) {
        double needed = gigabytes * (1 << 30);
        for (int i = 0; i < 60 && !closing.get() && monitor.free() < needed; i++) {
            if (i == 0) {
                tell.accept(new News("Waiting for another program to leave the GPU", 0, 0, null, null, seed, null));
            }
            try {
                Thread.sleep(1000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
        }
    }

    static boolean full(Throwable e) {
        for (Throwable t = e; t != null; t = t.getCause()) {
            if (t.getClass().getSimpleName().contains("OutOfMemory") || String.valueOf(t.getMessage()).contains("OutOfMemory")) {
                return true;
            }
        }
        return false;
    }

    /** The painter's own numbers for a picture, kept beside it: a later change starts from them. */
    private static Path patchesOf(String name) {
        return GALLERY.resolve("patches").resolve(name.replace(".png", ".f32"));
    }

    private static final String SAME = "Make this picture larger and sharper, with the same composition";

    /** The words of a picture, for a larger print. */
    private static Path wordsOf(String name) {
        return GALLERY.resolve("patches").resolve(name.replace(".png", ".txt"));
    }

    static boolean named(String name) {
        return name.matches("[0-9]+-[0-9]+\\.png");
    }

    private static float[] patches(String name) throws IOException {
        if (!named(name)) {
            throw new IOException("not a picture");
        }
        var numbers = java.nio.ByteBuffer.wrap(java.nio.file.Files.readAllBytes(patchesOf(name))).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        float[] patches = new float[numbers.remaining()];
        numbers.get(patches);
        return patches;
    }

    private static void keep(float[] patches, String name) throws IOException {
        var bytes = java.nio.ByteBuffer.allocate(patches.length * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        bytes.asFloatBuffer().put(patches);
        java.nio.file.Files.createDirectories(patchesOf(name).getParent());
        java.nio.file.Files.write(patchesOf(name), bytes.array());
    }

    /** The words that a picture began with, before all changes. */
    private static String first(String name) throws IOException {
        Story story = Story.of(Print.made(GALLERY.resolve(name)));
        for (int i = 0; i < 50 && story.from() != null && story.there(); i++) {
            story = Story.of(Print.made(GALLERY.resolve(story.from())));
        }
        return story.words();
    }

    /** The pictures between two others. They are only told to the page, not kept. */
    private void film(Job job, Consumer<News> tell) throws IOException {
        long start = System.nanoTime();
        var left = read(job.prompt(), job.artist(), job.seed(), tell);
        var right = read(first(job.to()), job.artist(), job.seed(), tell);
        var networks = networks(job.artist());
        long began = System.nanoTime();
        tell.accept(new News("Painting", 0, since(start), null, null, job.seed(), null));
        Frame frame = job.frame();
        float[] last = patches(job.to());
        float[] leftNoise = noise(Print.made(GALLERY.resolve(job.from())).seed(), last.length);
        float[] rightNoise = noise(Print.made(GALLERY.resolve(job.to())).seed(), last.length);
        float[] levels = networks.levels(frame.patches());
        int steps = levels.length - 1;
        var painted = new float[Morph.BETWEEN][];
        var preview = new Preview();
        for (int i = 0; i < Morph.BETWEEN; i++) {
            double part = Morph.part(i);
            float[] x = Morph.line(Morph.line(job.earlier(), last, part), Morph.arc(leftNoise, rightNoise, part), levels[Morph.FIRST]);
            Tensor words = new Artist.Thoughts(left.words(), Morph.line(left.numbers(), right.numbers(), part)).onGpu();
            try {
                for (int step = Morph.FIRST; step < steps; step++) {
                    long looking = System.nanoTime();
                    float[] way = networks.look(Tensor.of(x, 1, frame.patches(), Painter.CHANNELS), frame, null, null, words, levels[step], levels[step + 1]);
                    monitor.stepped(System.nanoTime() - looking);
                    for (int k = 0; k < x.length; k++) {
                        x[k] += (levels[step + 1] - levels[step]) * way[k];
                    }
                    String rough = step == steps - 1 ? inline(preview.of(x, frame.rows(), frame.cols())) : null;
                    tell.accept(new News("Painting", step + 1, since(start), rough, null, job.seed(), null, i));
                }
            } finally {
                words.release();
            }
            painted[i] = x;
        }
        Gpu.next();
        monitor.took("paint", "jitNN", "GPU", System.nanoTime() - began);
        if (developer == null) {
            developer = new Developer(Files.DEVELOPER.path());
        }
        tell.accept(new News("Developing", steps, since(start), null, null, job.seed(), null, 0));
        long developing = System.nanoTime();
        developer.develop(painted, frame.rows(), frame.cols(), (i, pixels) -> tell.accept(new News(i == Morph.BETWEEN - 1 ? "Done" : "Developed", steps, since(start),
                inline(Print.image(pixels, frame)), null, job.seed(), null, i)));
        monitor.took("develop", "jitNN", "GPU", System.nanoTime() - developing);
        LOG.infof("%d between two of %d x %d in %.1f s", Morph.BETWEEN, frame.width(), frame.height(), since(start));
    }

    private static float[] noise(long seed, int numbers) {
        var random = new Random(seed);
        var noise = new float[numbers];
        for (int i = 0; i < numbers; i++) {
            noise[i] = (float) random.nextGaussian();
        }
        return noise;
    }

    private void work(Job job, Consumer<News> tell) throws IOException {
        long start = System.nanoTime();
        if (job.to() != null) {
            film(job, tell);
            return;
        }
        double energy = monitor.energy();
        var read = read(job.share() == null ? job.prompt() : Repaint.ask(job.prompt()), job.artist(), job.seed(), tell);
        long began = System.nanoTime();
        tell.accept(new News("Painting", 0, since(start), null, null, job.seed(), null));
        Tensor words = read.onGpu();
        float[] known = job.share() == null ? job.earlier() : Repaint.hole(job.earlier(), job.share());
        if (job.window() != null) {
            known = job.window().cut(known);
        }
        Tensor before = known == null ? null : Tensor.persistent(Tensor.of(known, 1, known.length / Painter.CHANNELS, Painter.CHANNELS));
        var painted = new float[job.count()][];
        try {
            for (int draft = 0; draft < job.count(); draft++) {
                painted[draft] = paint(job, draft, words, before, start, tell);
            }
        } finally {
            words.release();
            if (before != null) {
                before.release();
            }
        }
        Gpu.next();
        monitor.took("paint", "jitNN", "GPU", System.nanoTime() - began);
        if (developer == null) {
            developer = new Developer(Files.DEVELOPER.path());
        }
        java.nio.file.Files.createDirectories(GALLERY);
        int steps = networks.levels(job.frame().patches()).length - 1;
        tell.accept(new News("Developing", steps, since(start), null, null, job.seed(), null, 0));
        long[] last = {System.nanoTime()};
        developer.develop(painted, job.frame().rows(), job.frame().cols(), (draft, pixels) -> {
            long seed = job.seed() + draft;
            BufferedImage image = Print.image(pixels, job.frame());
            if (job.share() != null) {
                image = Repaint.join(javax.imageio.ImageIO.read(GALLERY.resolve(job.from()).toFile()), image, job.share(), job.frame());
            }
            String name = System.currentTimeMillis() + "-" + seed + ".png";
            String from = job.from() == null ? "" : job.larger() ? " (a larger print of " + job.from() + ")" : " (a change of " + job.from() + ")";
            Print.write(image, GALLERY.resolve(name), job.prompt() + from, seed, job.artist().network);
            keep(painted[draft], name);
            // "add a second moon" must not add a third one to the larger print
            java.nio.file.Files.writeString(wordsOf(name), job.from() == null || job.larger() ? job.prompt() : SAME);
            monitor.took("develop", "jitNN", "GPU", System.nanoTime() - last[0]);
            last[0] = System.nanoTime();
            boolean done = draft == job.count() - 1;
            tell.accept(new News(done ? "Done" : "Developed", steps, since(start), null, name, seed, null, draft));
            if (!done) {
                tell.accept(new News("Developing", steps, since(start), null, null, seed + 1, null, draft + 1));
            }
        });
        monitor.used(monitor.energy() - energy, job.count());
        LOG.infof("%d of %d x %d in %.1f s", job.count(), job.frame().width(), job.frame().height(), since(start));
    }

    private Artist.Thoughts read(String prompt, Artist artist, long seed, Consumer<News> tell) throws IOException {
        var networks = networks(artist);
        String key = artist.key + " " + prompt;
        var read = prompts.get(key);
        if (read == null) {
            long began = System.nanoTime();
            tell.accept(new News("Reading your words", 0, 0, null, null, seed, null));
            read = networks.read(prompt);
            if (prompts.size() >= 16) {
                prompts.clear();
            }
            prompts.put(key, read);
            monitor.took("read", artist.readsOnGpu ? "jitNN" : "jinfer", artist.readsOnGpu ? "GPU" : "CPU", System.nanoTime() - began);
        }
        return read;
    }

    /** From noise to the patches of a clean picture. */
    private float[] paint(Job job, int draft, Tensor words, Tensor before, long start, Consumer<News> tell) throws IOException {
        var window = job.window();
        Frame frame = window == null ? job.frame() : window.frame();
        Frame earlier = window == null ? job.before() : frame;
        float[] share = window == null ? job.share() : window.cut(job.share());
        float[] stays = window == null ? job.earlier() : window.cut(job.earlier());
        int patches = frame.patches();
        long seed = job.seed() + draft;
        var preview = new Preview();
        float[] x = noise(seed, patches * Painter.CHANNELS);
        float[] noise = share == null ? null : x.clone();
        float[] levels = networks.levels(patches);
        for (int step = 0; step < levels.length - 1; step++) {
            Tensor noisy = Tensor.of(x, 1, patches, Painter.CHANNELS);
            long looking = System.nanoTime();
            float[] way = networks.look(noisy, frame, before, earlier, words, levels[step], levels[step + 1]);
            monitor.stepped(System.nanoTime() - looking);
            float[] guess = new float[x.length];
            for (int i = 0; i < x.length; i++) {
                guess[i] = x[i] - levels[step] * way[i];
                x[i] += (levels[step + 1] - levels[step]) * way[i];
            }
            if (share != null) {
                Repaint.hold(x, noise, stays, share, levels[step + 1]);
                Repaint.hold(guess, noise, stays, share, 0);
            }
            float[] rough = window == null ? guess : window.paste(job.earlier(), guess);
            tell.accept(new News("Painting", step + 1, since(start), inline(preview.of(rough, job.frame().rows(), job.frame().cols())), null, seed, null, draft));
        }
        return window == null ? x : window.paste(job.earlier(), x);
    }

    private static News problem(String text) {
        return new News("", 0, 0, null, null, 0, text);
    }

    private static double since(long start) {
        return Math.round((System.nanoTime() - start) / 1e8) / 10.0;
    }

    private static String inline(BufferedImage image) throws IOException {
        var out = new ByteArrayOutputStream();
        javax.imageio.ImageIO.write(image, "png", out);
        return "data:image/png;base64," + Base64.getEncoder().encodeToString(out.toByteArray());
    }
}

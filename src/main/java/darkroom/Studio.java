package darkroom;

import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Base64;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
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

/** One picture after another. The three networks take turns on the GPU, since they do not fit together in 8 GB. */
@ApplicationScoped
@jakarta.ws.rs.Path("/api")
public class Studio {

    private static final Logger LOG = Logger.getLogger("Darkroom");
    private static final Path GALLERY = Path.of(System.getProperty("gallery", System.getProperty("user.home") + "/Pictures/darkroom/made"));
    private static final int STEPS = 4;
    private static final Pattern REFUSED = Pattern.compile("\\b(nude|nudes|naked|nsfw|porn\\w*|sex|sexy|sexual\\w*|erotic\\w*|topless|hentai|genital\\w*|lingerie|undress\\w*)\\b", Pattern.CASE_INSENSITIVE);

    private static final String GPU = gpu();

    /** The name of the NVIDIA GPU as the Linux driver tells it, or of the chip of a Mac, or nothing. */
    private static String gpu() {
        if (Mac.HERE) {
            return Mac.chip();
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
     * @param walk   whether that picture should grow to the right, with these words or, without any, with its own
     * @param count  how many drafts to make, with seeds that follow each other
     * @param painter "moss" for MOSS-Image, anything else for FLUX.2; only FLUX.2 can change or enlarge a picture, also those of MOSS-Image
     * @param id     any text that is new for each order, to stop it by
     */
    public record Order(String prompt, Integer size, String shape, Long seed, String from, Boolean larger, Boolean walk, Integer count, String painter, String id) {
    }

    /** What the thread of the GPU does for an order. */
    private record Job(String prompt, float[] earlier, Frame before, String from, boolean larger, boolean walk, Frame frame, long seed, int count, boolean moss, String id) {
    }

    /** What the page hears: a stage, a rough picture, or the name of the finished one. */
    public record News(String stage, int step, double seconds, String preview, String file, long seed, String problem, int draft) {

        News(String stage, int step, double seconds, String preview, String file, long seed, String problem) {
            this(stage, step, seconds, preview, file, seed, problem, 0);
        }
    }

    /** What the page asks for until it may paint. */
    public record Status(boolean ready, String text, String problem, String gpu) {
    }

    private final Monitor monitor;

    Studio(Monitor monitor) {
        this.monitor = monitor;
        monitor.pictures(waiting);
    }

    private volatile Status status = new Status(false, "Starting", "", GPU);

    void start(@Observes StartupEvent event) {
        Thread.ofPlatform().name("downloads").daemon().start(() -> {
            try {
                String missing = Needs.missing();
                if (!missing.isEmpty()) {
                    LOG.error(missing);
                    status = new Status(false, "", missing, GPU);
                    return;
                }
                download();
                status = new Status(true, "", "", GPU);
            } catch (IOException | InterruptedException e) {
                LOG.error("No download", e);
                status = new Status(false, "", "The download failed: " + e.getMessage() + ". Start Darkroom again to continue it.", GPU);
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
                status = new Status(false, String.format(java.util.Locale.ROOT, "Downloading the networks, only this once: %.1f of %.1f GB%s", have / 1e9, all / 1e9, time), "", GPU);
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
    private final Map<String, float[]> prompts = new ConcurrentHashMap<>();
    private final AtomicLong waiting = new AtomicLong();

    @POST
    @jakarta.ws.rs.Path("paint")
    @Produces("application/x-ndjson")
    public Multi<News> paint(Order order) {
        boolean larger = Boolean.TRUE.equals(order.larger());
        boolean walk = Boolean.TRUE.equals(order.walk()) && order.from() != null;
        String words = order.prompt() == null ? "" : order.prompt().strip();
        int size = Math.clamp(order.size() == null ? 1024 : order.size(), 256, 1024) / 256 * 256;
        Frame frame = Frame.of(size, order.shape());
        Frame before = null;
        float[] earlier;
        try {
            earlier = order.from() == null ? null : patches(order.from());
            if (earlier != null) {
                before = Print.made(GALLERY.resolve(order.from())).frame();
                frame = walk ? Panorama.window(before.rows()) : larger ? before.large() : before;
                if (walk && Panorama.ends(before)) {
                    return Multi.createFrom().item(problem("This is as far as it goes: " + Panorama.PIECES + " pieces."));
                }
                if (!walk && !before.usual()) {
                    return Multi.createFrom().item(problem("A panorama can only grow. It is too large to be changed."));
                }
            }
            if (walk) {
                String scene = scene(order.from());
                words = words.isEmpty() ? scene : Panorama.next(words, scene);
            }
            if (larger && earlier != null && words.isEmpty()) {
                words = java.nio.file.Files.readString(wordsOf(order.from()));
            }
        } catch (IOException e) {
            return Multi.createFrom().item(problem("This picture cannot be changed: Darkroom no longer has its patches."));
        }
        String prompt = words;
        long seed = order.seed() == null ? new Random().nextInt(1_000_000) : order.seed();
        boolean moss = "moss".equals(order.painter()) && earlier == null;
        int count = Math.clamp(order.count() == null ? 1 : order.count(), 1, 4);
        var job = new Job(prompt, earlier, before, order.from(), larger, walk, frame, seed, earlier == null ? count : 1, moss, order.id());
        if (closing.get()) {
            return Multi.createFrom().item(problem("Darkroom is closing."));
        }
        if (!status.ready()) {
            return Multi.createFrom().item(problem("The networks are not here yet."));
        }
        if (prompt.isEmpty() || prompt.length() > 1500) {
            return Multi.createFrom().item(problem("Describe the picture in up to 1500 letters."));
        }
        if (refused(prompt)) {
            return Multi.createFrom().item(problem("Darkroom does not make sexual pictures."));
        }
        return Multi.createFrom().<News>emitter(emitter -> {
            if (moss && !Files.TO_PAINT_WITH_MOSS.stream().allMatch(Files::there)) {
                Thread.ofPlatform().name("moss").daemon().start(() -> fetchMoss(job, emitter));
                return;
            }
            if (waiting.getAndIncrement() > 0) {
                emitter.emit(new News("Waiting for the picture before", 0, 0, null, null, seed, null));
            }
            gpu.execute(() -> {
                try {
                    if (!emitter.isCancelled()) {
                        Consumer<News> tell = news -> {
                            if (closing.get() || job.id() != null && unwanted.contains(job.id())) {
                                throw new Stopped();
                            }
                            emitter.emit(news);
                        };
                        room(job, tell);
                        try {
                            work(job, tell);
                        } catch (Stopped e) {
                            throw e;
                        } catch (RuntimeException e) {
                            if (!full(e)) {
                                throw e;
                            }
                            LOG.warn("The GPU was full; trying once more");
                            forget();
                            room(job, tell);
                            work(job, tell);
                        }
                    }
                } catch (Stopped e) {
                    JitnnRuntime.reset(); // the networks stay in the memory of the host
                    emitter.emit(new News("Stopped", 0, 0, null, null, seed, null));
                } catch (Throwable e) {
                    LOG.error("No picture", e);
                    forget();
                    emitter.emit(problem(full(e) ? "The GPU has too little free memory. Close other programs that use it, or choose a smaller size." : "That did not work: " + e.getMessage()));
                } finally {
                    if (job.id() != null) {
                        unwanted.remove(job.id());
                    }
                    waiting.decrementAndGet();
                    emitter.complete();
                }
            });
        });
    }

    /** The second painter comes when it is first chosen. The other one can work meanwhile. */
    private void fetchMoss(Job job, io.smallrye.mutiny.subscription.MultiEmitter<? super News> emitter) {
        try {
            long all = Files.TO_PAINT_WITH_MOSS.stream().mapToLong(Files::size).sum();
            long[] done = {0};
            for (Files file : Files.TO_PAINT_WITH_MOSS) {
                file.get(part -> {
                    if (emitter.isCancelled() || job.id() != null && unwanted.contains(job.id())) {
                        throw new Stopped();
                    }
                    emitter.emit(new News(String.format(java.util.Locale.ROOT, "Downloading MOSS-Image, only this once: %.1f of %.1f GB", (done[0] + part * file.size()) / 1e9, all / 1e9), 0, 0, null, null, job.seed(), null));
                });
                done[0] += file.size();
            }
            emitter.emit(new News("Downloaded", 0, 0, null, null, job.seed(), null));
        } catch (Stopped e) {
            unwanted.remove(String.valueOf(job.id()));
            emitter.emit(new News("Stopped", 0, 0, null, null, job.seed(), null));
        } catch (Exception e) {
            LOG.error("No download", e);
            emitter.emit(problem("The download failed: " + e.getMessage() + ". Try again to continue it."));
        }
        emitter.complete();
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
    public java.util.List<Picture> pictures() throws IOException {
        java.nio.file.Files.createDirectories(GALLERY);
        try (var files = java.nio.file.Files.list(GALLERY)) {
            return files.map(f -> f.getFileName().toString()).filter(f -> f.endsWith(".png")).sorted(java.util.Comparator.reverseOrder()).limit(24)
                    .map(Picture::of).toList();
        }
    }

    /**
     * @param words what the picture was made from
     * @param from  the picture before this one, if this is a change or a larger print of it
     * @param there whether that picture is still in the gallery
     */
    public record Story(String words, long seed, int width, int height, String from, boolean there, boolean moss) {

        private static final Pattern FROM = Pattern.compile("(.*) \\(a (?:change of|larger print of|walk on from) ([0-9a-z-]+\\.png)\\)", Pattern.DOTALL);

        static Story of(Print.Made made) {
            var from = FROM.matcher(made.words());
            return from.matches() ? new Story(from.group(1), made.seed(), made.frame().width(), made.frame().height(), from.group(2), java.nio.file.Files.exists(GALLERY.resolve(from.group(2))), made.moss())
                    : new Story(made.words(), made.seed(), made.frame().width(), made.frame().height(), null, false, made.moss());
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

    /** What is to be seen in a picture: the words of a change only say what is different, so those before them count too. */
    private static String scene(String name) throws IOException {
        Story story = Story.of(Print.made(GALLERY.resolve(name)));
        boolean change = java.nio.file.Files.exists(wordsOf(name)) && java.nio.file.Files.readString(wordsOf(name)).equals(SAME);
        return change && story.there() ? scene(story.from()) + ". " + story.words() : story.words();
    }

    /** A plain list of words; a local tool with a small conscience, not a safety system. */
    static boolean refused(String prompt) {
        return REFUSED.matcher(prompt).find();
    }

    /**
     * @param changeable whether its patches are there, so that it can be changed
     * @param small      whether a larger print of it can be made
     * @param walkable   whether it can grow to the right
     * @param panorama   whether it has grown already
     */
    public record Picture(String name, boolean changeable, boolean small, boolean walkable, @com.fasterxml.jackson.annotation.JsonProperty("long") boolean panorama) {

        static Picture of(String name) {
            boolean kept = named(name) && java.nio.file.Files.exists(patchesOf(name));
            boolean usual = false;
            boolean ends = true;
            if (kept) {
                try {
                    Frame frame = Print.made(GALLERY.resolve(name)).frame();
                    usual = frame.usual();
                    ends = Panorama.ends(frame);
                } catch (IOException e) {
                    LOG.warnf("%s cannot be read: %s", name, e.getMessage());
                }
            }
            return new Picture(name, usual, usual && java.nio.file.Files.exists(wordsOf(name)) && patchesOf(name).toFile().length() < Frame.of(1024, "wide").patches() * Painter.CHANNELS * 4L, !ends, kept && !usual);
        }
    }

    /*
     * The networks stay in the memory of the host between pictures, so that they are read from the disk once. On the GPU they take turns:
     * JitnnRuntime.reset() frees it. Only the thread of the GPU uses them.
     */
    private PromptReader reader;
    private Painter painter;
    private MossReader mossReader;
    private MossPainter mossPainter;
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
    private void only(boolean moss) {
        if (moss ? painter != null || reader != null : mossPainter != null || mossReader != null) {
            forget();
            System.gc(); // the weights lie outside the heap, and go when the collector finds that nobody holds them
        }
    }

    /** After a failure, everything starts afresh. */
    private void forget() {
        if (reader != null) {
            reader.release();
        }
        if (painter != null) {
            painter.release();
        }
        if (mossPainter != null) {
            mossPainter.release();
        }
        mossReader = null;
        mossPainter = null;
        reader = null;
        painter = null;
        developer = null;
        JitnnRuntime.reset();
    }

    /** Waits up to a minute for other programs to leave the GPU, then lets the picture try. */
    private void room(Job job, Consumer<News> tell) {
        double needed = (job.frame().patches() <= 32 * 32 ? 4.0 : job.earlier() != null && !job.walk() ? 6.2 : 5.6) * (1 << 30);
        for (int i = 0; i < 60 && !closing.get() && monitor.free() < needed; i++) {
            if (i == 0) {
                tell.accept(new News("Waiting for another program to leave the GPU", 0, 0, null, null, job.seed(), null));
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

    private void work(Job job, Consumer<News> tell) throws IOException {
        long start = System.nanoTime();
        only(job.moss());
        float[] read = read(job, tell);
        long began = System.nanoTime();
        tell.accept(new News("Painting", 0, since(start), null, null, job.seed(), null));
        if (job.moss() && mossPainter == null) {
            mossPainter = new MossPainter(Files.MOSS.path(), Files.MOSS_STEPS.path());
        } else if (!job.moss() && painter == null) {
            painter = new Painter(Files.PAINTER.path());
        }
        int length = job.moss() ? read.length / MossReader.WIDTH : PromptReader.LENGTH;
        Tensor words = Tensor.persistent(Tensor.of(read, 1, length, read.length / length));
        Tensor before = job.earlier() == null || job.walk() ? null : Tensor.persistent(Tensor.of(job.earlier(), 1, job.earlier().length / Painter.CHANNELS, Painter.CHANNELS));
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
        JitnnRuntime.reset();
        monitor.took("paint", "jitNN", "GPU", System.nanoTime() - began);
        if (developer == null) {
            developer = new Developer(Files.DEVELOPER.path());
        }
        java.nio.file.Files.createDirectories(GALLERY);
        for (int draft = 0; draft < job.count(); draft++) {
            long seed = job.seed() + draft;
            began = System.nanoTime();
            tell.accept(new News("Developing", STEPS, since(start), null, null, seed, null, draft));
            BufferedImage image = Print.image(developer.develop(painted[draft], job.frame().rows(), job.frame().cols()), job.frame());
            JitnnRuntime.reset();
            if (job.walk()) {
                int known = Panorama.known(job.frame());
                int loose = Panorama.loose(job.frame());
                image = Panorama.append(javax.imageio.ImageIO.read(GALLERY.resolve(job.from()).toFile()), image, known * Frame.PATCH, loose * Frame.PATCH);
                painted[draft] = Panorama.append(job.earlier(), painted[draft], job.frame().rows(), known, loose);
            }
            String name = System.currentTimeMillis() + "-" + seed + ".png";
            String from = job.from() == null ? "" : job.walk() ? " (a walk on from " + job.from() + ")" : job.larger() ? " (a larger print of " + job.from() + ")" : " (a change of " + job.from() + ")";
            Print.write(image, GALLERY.resolve(name), job.prompt() + from, seed, job.moss());
            keep(painted[draft], name);
            // "add a second moon" must not add a third one to the larger print
            java.nio.file.Files.writeString(wordsOf(name), job.from() == null || job.larger() || job.walk() ? job.prompt() : SAME);
            monitor.took("develop", "jitNN", "GPU", System.nanoTime() - began);
            tell.accept(new News(draft == job.count() - 1 ? "Done" : "Developed", STEPS, since(start), null, name, seed, null, draft));
        }
        LOG.infof("%d of %d x %d in %.1f s", job.count(), job.frame().width(), job.frame().height(), since(start));
    }

    /** What the network has in mind after reading the words. */
    private float[] read(Job job, Consumer<News> tell) throws IOException {
        String key = (job.moss() ? "moss " : "flux ") + job.prompt();
        float[] read = prompts.get(key);
        if (read == null) {
            long began = System.nanoTime();
            tell.accept(new News("Reading your words", 0, 0, null, null, job.seed(), null));
            if (job.moss()) {
                if (mossReader == null) {
                    mossReader = new MossReader(Files.MOSS_READER.path());
                }
                read = mossReader.read(job.prompt());
            } else {
                if (reader == null) {
                    reader = new PromptReader(Files.READER.path(), Files.TOKENIZER.path());
                }
                read = reader.read(job.prompt()).toFloatArray();
                JitnnRuntime.reset();
            }
            if (prompts.size() >= 16) {
                prompts.clear();
            }
            prompts.put(key, read);
            monitor.took("read", job.moss() ? "jinfer" : "jitNN", job.moss() ? "CPU" : "GPU", System.nanoTime() - began);
        }
        return read;
    }

    /** From noise to the patches of a clean picture. */
    private float[] paint(Job job, int draft, Tensor words, Tensor before, long start, Consumer<News> tell) throws IOException {
        Frame frame = job.frame();
        int patches = frame.patches();
        long seed = job.seed() + draft;
        var preview = new Preview();
        var random = new Random(seed);
        float[] x = new float[patches * Painter.CHANNELS];
        for (int i = 0; i < x.length; i++) {
            x[i] = (float) random.nextGaussian();
        }
        int known = job.walk() ? Panorama.known(frame) : 0;
        float[] noise = job.walk() ? x.clone() : null;
        float[] end = job.walk() ? Panorama.end(job.earlier(), frame.rows(), known) : null;
        float[] levels = job.moss() ? MossPainter.levels(STEPS) : Painter.levels(STEPS, patches);
        for (int step = 0; step < STEPS; step++) {
            Tensor noisy = Tensor.of(x, 1, patches, Painter.CHANNELS);
            float[] way = (job.moss() ? mossPainter.look(noisy, frame, words, levels[step]) : painter.look(noisy, frame, before, before == null ? null : job.before(), words, levels[step])).toFloatArray();
            float[] guess = new float[x.length];
            for (int i = 0; i < x.length; i++) {
                guess[i] = x[i] - levels[step] * way[i];
                x[i] += (levels[step + 1] - levels[step]) * way[i];
            }
            if (job.walk()) {
                Panorama.hold(x, noise, end, frame.rows(), Panorama.loose(frame), levels[step + 1]);
            }
            // of a panorama, the page shows the new part behind the picture it has
            var rough = preview.of(guess, frame.rows(), frame.cols()).getSubimage(2 * known, 0, 2 * (frame.cols() - known), 2 * frame.rows());
            tell.accept(new News("Painting", step + 1, since(start), inline(rough), null, seed, null, draft));
        }
        return x;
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

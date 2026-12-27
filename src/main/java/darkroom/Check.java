package darkroom;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;

import ai.beestream.jitnn.Tensor;

/** Compares each network with the numbers that check/ref/ref.py wrote. Arguments: text, look, change, wide, paint, develop. */
final class Check {

    private static final Path FOLDER = Path.of(System.getProperty("check", "check"));
    private static final Path NUMBERS = FOLDER.resolve("ref/num");
    private static final int SIDE = 16;
    private static final Frame SQUARE = new Frame(SIDE, SIDE);
    private static final Path MOSS = Path.of(System.getProperty("user.home"), ".cache/darkroom");
    private static Painter kept;

    public static void main(String[] args) throws Exception {
        for (String part : args) {
            long start = System.nanoTime();
            switch (part) {
                case "text" -> {
                    var reader = new PromptReader(Files.READER.path(), Files.TOKENIZER.path());
                    String prompt = "A red fox standing in heavy rain on a mossy forest path at dusk";
                    String ids = String.join(" ", java.util.Arrays.stream(reader.numbers(prompt)).mapToObj(String::valueOf).toList());
                    System.out.println("same words: " + ids.equals(java.nio.file.Files.readString(NUMBERS.resolve("ids.txt")).strip()));
                    float[] mine = reader.read(prompt).toFloatArray();
                    float[] theirs = numbers("prompt.bin");
                    int words = reader.numbers(prompt).length * 7680;
                    compare("prompt, words", mine, theirs, 0, words);
                    compare("prompt, padding", mine, theirs, words, mine.length);
                }
                case "look" -> {
                    float level = Painter.levels(4, SIDE * SIDE)[0];
                    float[] mine = painter().look(noise(), SQUARE, prompt(), level).toFloatArray();
                    compare("first look", mine, numbers("look.bin"), 0, mine.length);
                }
                case "change" -> { // the first look with an earlier picture beside the noise
                    float level = Painter.levels(4, SIDE * SIDE)[0];
                    Tensor earlier = Tensor.of(numbers("clean.bin"), 1, SIDE * SIDE, 128);
                    float[] mine = painter().look(noise(), SQUARE, earlier, SQUARE, prompt(), level).toFloatArray();
                    compare("first look, with an earlier picture", mine, numbers("change.bin"), 0, mine.length);
                }
                case "wide" -> { // shapes that are not square, and an earlier picture of another size
                    var frame = Frame.of(256, "wide");
                    var before = new Frame(8, 14);
                    float[] noise = java.util.Arrays.copyOf(numbers("noise.bin"), frame.patches() * 128);
                    float[] clean = numbers("clean.bin");
                    Tensor earlier = Tensor.of(java.util.Arrays.copyOf(clean, before.patches() * 128), 1, before.patches(), 128);
                    float[] mine = painter().look(Tensor.of(noise, 1, frame.patches(), 128), frame, earlier, before, prompt(), Painter.levels(4, SIDE * SIDE)[0]).toFloatArray();
                    compare("first look, wide", mine, numbers("wide.bin"), 0, mine.length);
                    ai.beestream.jitnn.JitnnRuntime.reset();
                    float[] pixels = new Developer(Files.DEVELOPER.path()).develop(java.util.Arrays.copyOf(clean, frame.patches() * 128), frame.rows(), frame.cols());
                    compare("pixels, wide", pixels, numbers("widepixels.bin"), 0, pixels.length);
                }
                case "paint" -> {
                    float[] levels = Painter.levels(4, SIDE * SIDE);
                    System.out.println("levels " + java.util.Arrays.toString(levels));
                    Painter painter = painter();
                    float[] x = numbers("noise.bin");
                    for (int step = 0; step < 4; step++) {
                        long began = System.nanoTime();
                        float[] way = painter.look(Tensor.of(x, 1, SIDE * SIDE, 128), SQUARE, prompt(), levels[step]).toFloatArray();
                        for (int i = 0; i < x.length; i++) {
                            x[i] += (levels[step + 1] - levels[step]) * way[i];
                        }
                        System.out.printf("step %d: %.0f ms%n", step + 1, (System.nanoTime() - began) / 1e6);
                    }
                    compare("clean picture", x, numbers("clean.bin"), 0, x.length);
                }
                case "speed" -> { // the time of each step at the size of the default picture; with -Djitnn.profile=true, also of each operation
                    int side = Integer.getInteger("side", 64);
                    Painter painter = kept != null ? kept : painter();
                    var random = new java.util.Random(1);
                    float[] x = new float[side * side * Painter.CHANNELS];
                    for (int i = 0; i < x.length; i++) {
                        x[i] = (float) random.nextGaussian();
                    }
                    for (int step = 0; step < Integer.getInteger("steps", 3); step++) {
                        ai.beestream.jitnn.JitnnRuntime.kernelBreakdown();
                        long began = System.nanoTime();
                        var frame = new Frame(side, side);
                        boolean change = Boolean.getBoolean("change");
                        painter.look(Tensor.of(x, 1, side * side, Painter.CHANNELS), frame, change ? Tensor.of(x, 1, side * side, Painter.CHANNELS) : null, change ? frame : null, prompt(), 0.7f).toFloatArray();
                        System.out.printf("step %d: %.0f ms%n", step + 1, (System.nanoTime() - began) / 1e6);
                    }
                    ai.beestream.jitnn.JitnnRuntime.kernelBreakdown().entrySet().stream().sorted((a, b) -> Long.compare(b.getValue()[1], a.getValue()[1])).limit(16)
                            .forEach(e -> System.out.printf("%9.1f ms %5d x %s%n", e.getValue()[1] / 1e6, e.getValue()[0], e.getKey()));
                    if (Boolean.getBoolean("keep")) {
                        kept = painter;
                    } else {
                        painter.release();
                    }
                    ai.beestream.jitnn.JitnnRuntime.reset();
                }
                case "develop" -> {
                    float[] mine = new Developer(Files.DEVELOPER.path()).develop(numbers("clean.bin"), SIDE, SIDE);
                    compare("pixels", mine, numbers("pixels.bin"), 0, mine.length);
                }
                case "moss-text" -> {
                    var reader = new MossReader(MOSS.resolve("Qwen3.5-9B-Q4_K_M.gguf"));
                    String prompt = "A red fox standing in heavy rain on a mossy forest path at dusk";
                    int[] ids = reader.numbers(prompt);
                    System.out.println("same words: " + String.join(" ", java.util.Arrays.stream(ids).mapToObj(String::valueOf).toList()).equals(java.nio.file.Files.readString(NUMBERS.resolve("moss/ids.txt")).strip()));
                    long began = System.nanoTime();
                    float[] mine = reader.read(ids);
                    System.out.printf("%d words in %.0f ms%n", ids.length, (System.nanoTime() - began) / 1e6);
                    compare("words", mine, numbers("moss/prompt.bin"), 0, mine.length);
                    for (int word = 0; word < ids.length; word += 6) {
                        compare("word " + word, mine, numbers("moss/prompt.bin"), word * MossReader.WIDTH, (word + 1) * MossReader.WIDTH);
                    }
                }
                case "moss-look", "moss-paint" -> {
                    var painter = new MossPainter(MOSS.resolve("MOSS-Image-SFT-Q4_K_M.gguf"), MOSS.resolve("moss_image_sft_4step_v2.0.safetensors"));
                    float[] words = numbers("moss/prompt.bin");
                    Tensor prompt = Tensor.of(words, 1, words.length / MossReader.WIDTH, MossReader.WIDTH);
                    float[] levels = MossPainter.levels(4);
                    System.out.println("levels " + java.util.Arrays.toString(levels));
                    float[] x = numbers("moss/noise.bin");
                    for (int step = 0; step < (part.equals("moss-look") ? 1 : 4); step++) {
                        long began = System.nanoTime();
                        float[] way = painter.look(Tensor.of(x, 1, SIDE * SIDE, 128), SQUARE, prompt, levels[step]).toFloatArray();
                        System.out.printf("step %d: %.0f ms%n", step + 1, (System.nanoTime() - began) / 1e6);
                        if (step == 0) {
                            compare("first look", way, numbers("moss/look.bin"), 0, way.length);
                        }
                        for (int i = 0; i < x.length; i++) {
                            x[i] += (levels[step + 1] - levels[step]) * way[i];
                        }
                    }
                    if (part.equals("moss-paint")) {
                        compare("clean picture", x, numbers("moss/clean.bin"), 0, x.length);
                    }
                }
                case "moss-picture" -> { // a whole picture from a prompt, as the app would make it: -Dprompt, -Dsize, -Dshape, -Dseed, -Dout
                    long began = System.nanoTime();
                    float[] words;
                    words = new MossReader(MOSS.resolve("Qwen3.5-9B-Q4_K_M.gguf")).read(System.getProperty("prompt"));
                    System.out.printf("%d words read, %.1f s%n", words.length / MossReader.WIDTH, (System.nanoTime() - began) / 1e9);
                    began = System.nanoTime();
                    var painter = new MossPainter(MOSS.resolve("MOSS-Image-SFT-Q4_K_M.gguf"), MOSS.resolve("moss_image_sft_4step_v2.0.safetensors"));
                    Tensor prompt = Tensor.of(words, 1, words.length / MossReader.WIDTH, MossReader.WIDTH);
                    var frame = Frame.of(Integer.getInteger("size", 1024), System.getProperty("shape", "square"));
                    var random = new java.util.Random(Long.getLong("seed", 1));
                    float[] x = new float[frame.patches() * 128];
                    for (int i = 0; i < x.length; i++) {
                        x[i] = (float) random.nextGaussian();
                    }
                    float[] levels = MossPainter.levels(4);
                    for (int step = 0; step < 4; step++) {
                        float[] way = painter.look(Tensor.of(x, 1, frame.patches(), 128), frame, prompt, levels[step]).toFloatArray();
                        for (int i = 0; i < x.length; i++) {
                            x[i] += (levels[step + 1] - levels[step]) * way[i];
                        }
                        System.out.printf("step %d, %.1f s, %d MB between the layers%n", step + 1, (System.nanoTime() - began) / 1e9, ai.beestream.jitnn.JitnnRuntime.lastIntermediateBytes() >> 20);
                    }
                    painter.release();
                    ai.beestream.jitnn.JitnnRuntime.reset();
                    float[] pixels = new Developer(Files.DEVELOPER.path()).develop(x, frame.rows(), frame.cols());
                    int wide = frame.cols() * 16, high = frame.rows() * 16;
                    var image = new java.awt.image.BufferedImage(wide, high, java.awt.image.BufferedImage.TYPE_INT_RGB);
                    for (int i = 0; i < wide * high; i++) {
                        int rgb = 0;
                        for (int c = 0; c < 3; c++) {
                            rgb = rgb << 8 | Math.clamp(Math.round((pixels[c * wide * high + i] + 1) * 127.5f), 0, 255);
                        }
                        image.setRGB(i % wide, i / wide, rgb);
                    }
                    javax.imageio.ImageIO.write(image, "png", new java.io.File(System.getProperty("out", "target/moss.png")));
                    System.out.printf("developed, %.1f s%n", (System.nanoTime() - began) / 1e9);
                }
                case "walk" -> walk();
                default -> throw new IllegalArgumentException(part);
            }
            System.out.printf("%s took %.1f s%n", part, (System.nanoTime() - start) / 1e9);
        }
        System.exit(0);
    }

    /**
     * A picture that grows to the right: -Dprompt, -Dsize, -Dshape, -Dseed, -Dpieces, -Dout (a name without an end). -Dsees=ab makes it twice from
     * the same start, and | in the prompt parts the words of the start and of each piece: a) the painter sees the end of the picture only under noise, b) also clean, as an earlier picture. A start that is there
     * already is used again.
     */
    private static void walk() throws IOException {
        long began = System.nanoTime();
        String out = System.getProperty("out", "target/walk");
        long seed = Long.getLong("seed", 1);
        var frame = Frame.of(Integer.getInteger("size", 512), System.getProperty("shape", "square"));
        var reader = new PromptReader(Files.READER.path(), Files.TOKENIZER.path());
        var read = new java.util.ArrayList<float[]>();
        for (String words : System.getProperty("prompt").split("\\|")) {
            read.add(reader.read(words.strip()).toFloatArray());
        }
        reader.release();
        ai.beestream.jitnn.JitnnRuntime.reset();
        System.out.printf("read, %.1f s%n", (System.nanoTime() - began) / 1e9);
        var painter = painter();
        var prompts = read.stream().map(r -> Tensor.persistent(Tensor.of(r, 1, PromptReader.LENGTH, r.length / PromptReader.LENGTH))).toList();
        var kept = Path.of(out + "-start.f32");
        float[] start;
        if (java.nio.file.Files.exists(kept)) {
            var bytes = ByteBuffer.wrap(java.nio.file.Files.readAllBytes(kept)).asFloatBuffer();
            start = new float[bytes.remaining()];
            bytes.get(start);
        } else {
            start = sample(painter, frame, prompts.getFirst(), null, false, seed);
            var bytes = ByteBuffer.allocate(4 * start.length);
            bytes.asFloatBuffer().put(start);
            java.nio.file.Files.write(kept, bytes.array());
        }
        int rows = frame.rows();
        var window = Panorama.window(rows);
        int known = Panorama.known(window);
        var windows = new java.util.LinkedHashMap<String, java.util.List<float[]>>();
        for (String sees : System.getProperty("sees", "a").split("")) {
            float[] all = start;
            var made = new java.util.ArrayList<float[]>();
            for (int piece = 1; piece <= Integer.getInteger("pieces", 1); piece++) {
                float[] x = sample(painter, window, prompts.get(Math.min(piece, prompts.size() - 1)), Panorama.end(all, rows, known), sees.equals("b"), seed + piece);
                made.add(x);
                all = Panorama.append(all, x, rows, known, Panorama.loose(window));
                System.out.printf("%s, piece %d, %.1f s%n", sees, piece, (System.nanoTime() - began) / 1e9);
            }
            windows.put(sees, made);
        }
        painter.release();
        ai.beestream.jitnn.JitnnRuntime.reset();
        var developer = new Developer(Files.DEVELOPER.path());
        var first = Print.image(developer.develop(start, rows, frame.cols()), frame);
        for (var way : windows.entrySet()) {
            var print = first;
            for (float[] x : way.getValue()) {
                ai.beestream.jitnn.JitnnRuntime.reset();
                print = Panorama.append(print, Print.image(developer.develop(x, rows, window.cols()), window), known * Frame.PATCH, Panorama.loose(window) * Frame.PATCH);
            }
            Print.write(print, Path.of(out + "-" + way.getKey() + ".png"), "", seed, false);
        }
        System.out.printf("developed, %.1f s%n", (System.nanoTime() - began) / 1e9);
    }

    private static float[] sample(Painter painter, Frame frame, Tensor prompt, float[] known, boolean clean, long seed) {
        var random = new java.util.Random(seed);
        float[] noise = new float[frame.patches() * Painter.CHANNELS];
        for (int i = 0; i < noise.length; i++) {
            noise[i] = (float) random.nextGaussian();
        }
        float[] x = noise.clone();
        float[] levels = Painter.levels(4, frame.patches());
        for (int step = 0; step < 4; step++) {
            var before = clean ? new Frame(frame.rows(), Panorama.known(frame)) : null;
            float[] way = painter.look(Tensor.of(x, 1, frame.patches(), Painter.CHANNELS), frame, clean ? Tensor.of(known, 1, before.patches(), Painter.CHANNELS) : null, before, prompt, levels[step]).toFloatArray();
            for (int i = 0; i < x.length; i++) {
                x[i] += (levels[step + 1] - levels[step]) * way[i];
            }
            if (known != null) {
                Panorama.hold(x, noise, known, frame.rows(), Panorama.loose(frame), levels[step + 1]);
            }
        }
        return x;
    }

    private static Painter painter() throws IOException {
        return new Painter(Files.PAINTER.path());
    }

    private static Tensor noise() throws IOException {
        return Tensor.of(numbers("noise.bin"), 1, SIDE * SIDE, 128);
    }

    private static Tensor prompt() throws IOException {
        return Tensor.of(numbers("prompt.bin"), 1, PromptReader.LENGTH, 7680);
    }

    private static float[] numbers(String name) throws IOException {
        var bytes = ByteBuffer.wrap(java.nio.file.Files.readAllBytes(NUMBERS.resolve(name))).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        float[] values = new float[bytes.remaining()];
        bytes.get(values);
        return values;
    }

    private static void compare(String what, float[] mine, float[] theirs, int from, int to) {
        double dot = 0, a = 0, b = 0, off = 0;
        for (int i = from; i < to; i++) {
            dot += (double) mine[i] * theirs[i];
            a += (double) mine[i] * mine[i];
            b += (double) theirs[i] * theirs[i];
            off += Math.pow(mine[i] - theirs[i], 2);
        }
        System.out.printf("%s: cosine %.6f, relative error %.5f%n", what, dot / Math.sqrt(a * b), Math.sqrt(off / b));
    }
}

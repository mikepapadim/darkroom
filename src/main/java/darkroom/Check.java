package darkroom;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;

import ai.beestream.jitnn.Tensor;

/** Compares each network with the numbers that check/ref/ref.py wrote. Arguments: text, look, change, wide, paint, develop, enlarge, sight, patches, sculpt, cast. */
final class Check {

    private static final Path FOLDER = Path.of(System.getProperty("check", "check"));
    private static final Path NUMBERS = Path.of(System.getProperty("numbers", FOLDER.resolve("ref/num").toString()));
    private static final int SIDE = 16;
    private static final Frame SQUARE = new Frame(SIDE, SIDE);
    private static final Path MOSS = Path.of(System.getProperty("user.home"), ".cache/darkroom");
    private static Painter kept;

    public static void main(String[] args) throws Exception {
        for (String part : args) {
            long start = System.nanoTime();
            switch (part) {
                case "text" -> {
                    var reader = new PromptReader(PromptReader.Kind.QWEN3, Files.READER.path(), Files.TOKENIZER.path());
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
                case "enlarge" -> { // from 256 x 384 to 512 x 768, against check/ref/enlarge.py
                    int rows = 512, cols = 768;
                    float[] large = numbers("enlarge/large.bin");
                    for (int i = 0; i < large.length; i++) {
                        large[i] = 2 * large[i] - 1;
                    }
                    long began = System.nanoTime();
                    float[] points = new Scanner(Files.SCANNER.path()).scan(new float[][] {large}, rows, cols)[0];
                    float[] scaled = points.clone();
                    for (int i = 0; i < points.length; i++) {
                        scaled[i] *= .3611f;
                    }
                    System.out.printf("scanned, %.1f s%n", (System.nanoTime() - began) / 1e9);
                    compare("points", scaled, numbers("enlarge/points.bin"), 0, points.length);
                    var enlarger = new Enlarger(Files.ENLARGER.path());
                    float[] sharp = null;
                    for (int i = 0; i < 2; i++) {
                        began = System.nanoTime();
                        sharp = enlarger.sharpen(numbers("enlarge/points.bin"), rows / 8, cols / 8, Enlarger.strength(2));
                        System.out.printf("sharpened, %.1f s%n", (System.nanoTime() - began) / 1e9);
                    }
                    compare("clean picture", sharp, numbers("enlarge/clean.bin"), 0, sharp.length);
                    enlarger.release();
                    ai.beestream.jitnn.JitnnRuntime.reset();
                    float[] clean = numbers("enlarge/clean.bin");
                    for (int i = 0; i < clean.length; i++) {
                        clean[i] /= .3611f;
                    }
                    var pixels = new float[1][];
                    new Developer(Files.SCANNER.path()).developPoints(new float[][] {clean}, rows / 8, cols / 8, (_, developed) -> pixels[0] = developed);
                    for (int i = 0; i < pixels[0].length; i++) {
                        pixels[0][i] = (Math.clamp(pixels[0][i], -1f, 1f) + 1) / 2;
                    }
                    compare("pixels", pixels[0], numbers("enlarge/pixels.bin"), 0, pixels[0].length);
                    float[] small = Enlargement.colours(javax.imageio.ImageIO.read(NUMBERS.resolve("enlarge/small.png").toFile()));
                    float[] plain = Enlargement.plain(small, rows / 2, cols / 2, 2);
                    compare("plain", plain, numbers("enlarge/large.bin"), 0, plain.length);
                    float[] end = numbers("enlarge/pixels.bin");
                    Enlargement.colour(end, plain, rows, cols);
                    compare("colours", end, numbers("enlarge/end.bin"), 0, end.length);
                    float[] whole = Enlargement.colours(new Enlargement(Files.ENLARGER.path(), Files.SCANNER.path())
                            .enlarge(javax.imageio.ImageIO.read(NUMBERS.resolve("enlarge/small.png").toFile()), 2, (_, _) -> {
                            }));
                    compare("the whole way", whole, numbers("enlarge/end.bin"), 0, whole.length);
                }
                case "enlarge-picture" -> { // a whole picture, as the app would make it: -Din, -Dtimes, -Dout, -Druns; with -Djitnn.profile=true, also the time of each operation
                    var image = javax.imageio.ImageIO.read(new java.io.File(System.getProperty("in")));
                    int times = Integer.getInteger("times", 2);
                    java.awt.image.BufferedImage large = null;
                    for (int run = 0; run < Integer.getInteger("runs", 1); run++) {
                        long[] began = {System.nanoTime()};
                        String[] last = {""};
                        large = new Enlargement(Files.ENLARGER.path(), Files.SCANNER.path())
                                .enlarge(image, times, (what, share) -> {
                                    if (!what.equals(last[0])) {
                                        System.out.printf("%.1f s: %s, %d MB between the layers before%n", (System.nanoTime() - began[0]) / 1e9, what, ai.beestream.jitnn.JitnnRuntime.lastIntermediateBytes() >> 20);
                                        ai.beestream.jitnn.JitnnRuntime.kernelBreakdown().entrySet().stream().sorted((a, b) -> Long.compare(b.getValue()[1], a.getValue()[1])).limit(12)
                                                .forEach(e -> System.out.printf("%9.1f ms %5d x %s%n", e.getValue()[1] / 1e6, e.getValue()[0], e.getKey()));
                                        last[0] = what;
                                    }
                                });
                        System.out.printf("%.1f s in all%n", (System.nanoTime() - began[0]) / 1e9);
                    }
                    long writing = System.nanoTime();
                    Print.write(large, Path.of(System.getProperty("out")), "", 0, Artist.FLUX_2.network);
                    System.out.printf("%.2f s to write it%n", (System.nanoTime() - writing) / 1e9);
                }
                case "flux3-text" -> {
                    var reader = new PromptReader(PromptReader.Kind.QWEN3_VL, Files.FLUX_3_READER.path(), Files.TOKENIZER.path());
                    String prompt = "A red fox standing in heavy rain on a mossy forest path at dusk";
                    String ids = String.join(" ", java.util.Arrays.stream(reader.numbers(prompt)).mapToObj(String::valueOf).toList());
                    System.out.println("same words: " + ids.equals(java.nio.file.Files.readString(NUMBERS.resolve("flux3/ids.txt")).strip()));
                    float[] mine = reader.read(prompt).toFloatArray();
                    float[] theirs = numbers("flux3/prompt.bin");
                    int words = reader.numbers(prompt).length * Flux3Painter.THOUGHTS;
                    compare("prompt, words", mine, theirs, 0, words);
                    compare("prompt, padding", mine, theirs, words, mine.length);
                    reader.release();
                    ai.beestream.jitnn.JitnnRuntime.reset();
                }
                case "flux3-paint", "flux3-change" -> {
                    var painter = new Flux3Painter(Files.FLUX_3.path());
                    float[] words = numbers("flux3/prompt.bin");
                    Tensor prompt = Tensor.persistent(Tensor.of(words, 1, words.length / Flux3Painter.THOUGHTS, Flux3Painter.THOUGHTS));
                    float[] levels = Flux3Painter.levels(4);
                    System.out.println("levels " + java.util.Arrays.toString(levels));
                    float[] x = numbers("flux3/noise.bin");
                    if (part.equals("flux3-change")) {
                        Tensor earlier = Tensor.of(numbers("flux3/clean.bin"), 1, SIDE * SIDE, 128);
                        float[] way = painter.look(Tensor.of(x, 1, SIDE * SIDE, 128), SQUARE, earlier, SQUARE, prompt, levels[0], levels[1]).toFloatArray();
                        compare("first look, with an earlier picture", way, numbers("flux3/change.bin"), 0, way.length);
                    } else {
                        for (int step = 0; step < 4; step++) {
                            long began = System.nanoTime();
                            float[] way = painter.look(Tensor.of(x, 1, SIDE * SIDE, 128), SQUARE, null, null, prompt, levels[step], levels[step + 1]).toFloatArray();
                            System.out.printf("step %d: %.0f ms%n", step + 1, (System.nanoTime() - began) / 1e6);
                            if (step == 0) {
                                compare("first look", way, numbers("flux3/look.bin"), 0, way.length);
                            }
                            for (int i = 0; i < x.length; i++) {
                                x[i] += (levels[step + 1] - levels[step]) * way[i];
                            }
                        }
                        compare("clean picture", x, numbers("flux3/clean.bin"), 0, x.length);
                    }
                    painter.release();
                    ai.beestream.jitnn.JitnnRuntime.reset();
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
                case "sight", "patches" -> { // against check/ref/object.py
                    float[] colours = Enlargement.colours(javax.imageio.ImageIO.read(NUMBERS.resolve("object/prepared.png").toFile()));
                    if (part.equals("sight")) {
                        var sight = new Sight(Files.SIGHT.path());
                        for (int i = 0; i < 2; i++) {
                            long began = System.nanoTime();
                            float[] mine = sight.look(colours, Cutout.SIDE);
                            System.out.printf("%.2f s%n", (System.nanoTime() - began) / 1e9);
                            compare("sight", mine, numbers("object/sight.bin"), 0, mine.length);
                        }
                        sight.release();
                    } else {
                        for (int i = 0; i < colours.length; i++) {
                            colours[i] = 2 * colours[i] - 1;
                        }
                        float[] mine = new Scanner(Files.DEVELOPER.path()).patches(colours, Cutout.SIDE, Cutout.SIDE);
                        compare("patches", mine, numbers("object/patches.bin"), 0, mine.length);
                    }
                    ai.beestream.jitnn.JitnnRuntime.reset();
                }
                case "sculpt" -> { // -Dsteps: 20 or 10, or 1 for the first look only
                    var sculptor = new Sculptor(Files.SCULPTOR.path());
                    long began = System.nanoTime();
                    sculptor.show(numbers("object/sight.bin"), numbers("object/patches.bin"));
                    System.out.printf("shown, %.2f s%n", (System.nanoTime() - began) / 1e9);
                    float[] idea = numbers("object/noise.bin");
                    int all = Sculptor.ROWS * Sculptor.CHANNELS;
                    int steps = Integer.getInteger("steps", Sculptor.STEPS);
                    float[] levels = Sculptor.levels(steps);
                    for (int step = 0; step < steps; step++) {
                        ai.beestream.jitnn.JitnnRuntime.kernelBreakdown();
                        began = System.nanoTime();
                        float[] way = sculptor.look(idea, levels[step]);
                        System.out.printf("step %d: %.0f ms, %d MB between the layers%n", step + 1, (System.nanoTime() - began) / 1e6, ai.beestream.jitnn.JitnnRuntime.lastIntermediateBytes() >> 20);
                        if (step == 0) {
                            compare("first look, idea", way, numbers("object/look.bin"), 0, all);
                            compare("first look, camera", way, numbers("object/look.bin"), all, way.length);
                        }
                        for (int i = 0; i < idea.length; i++) {
                            idea[i] += (levels[step + 1] - levels[step]) * way[i];
                        }
                    }
                    ai.beestream.jitnn.JitnnRuntime.kernelBreakdown().entrySet().stream().sorted((a, b) -> Long.compare(b.getValue()[1], a.getValue()[1])).limit(16)
                            .forEach(e -> System.out.printf("%9.1f ms %5d x %s%n", e.getValue()[1] / 1e6, e.getValue()[0], e.getKey()));
                    if (steps > 1) {
                        compare("idea", idea, numbers("object/idea" + steps + ".bin"), 0, all);
                    }
                    sculptor.release();
                    ai.beestream.jitnn.JitnnRuntime.reset();
                }
                case "cast" -> {
                    var caster = new Caster(Files.CASTER.path());
                    float[] idea = java.util.Arrays.copyOf(numbers("object/idea20.bin"), Sculptor.ROWS * Sculptor.CHANNELS);
                    float[] shares = caster.cut(numbers("object/middles.bin"), 128, idea);
                    compare("cut", shares, numbers("object/cut.bin"), 0, shares.length);
                    float[] said = caster.around(numbers("object/points.bin"), idea);
                    compare("around", said, numbers("object/around.bin"), 0, said.length);
                    for (int i = 0; i < 2; i++) {
                        long began = System.nanoTime();
                        byte[] spots = caster.cast(idea, 1);
                        System.out.printf("cast, %.2f s%n", (System.nanoTime() - began) / 1e9);
                        java.nio.file.Files.write(NUMBERS.resolve("object/mine.splat"), spots);
                    }
                    caster.release();
                    ai.beestream.jitnn.JitnnRuntime.reset();
                }
                case "statue" -> { // the whole way from a picture of a thing before a wall: -Din, -Dout, and -Dcut for the thing on black
                    var image = javax.imageio.ImageIO.read(new java.io.File(System.getProperty("in")));
                    var thing = Cutout.cut(Enlargement.colours(image), image.getHeight(), image.getWidth());
                    if (System.getProperty("cut") != null) {
                        var cut = new java.awt.image.BufferedImage(Cutout.SIDE, Cutout.SIDE, java.awt.image.BufferedImage.TYPE_INT_RGB);
                        int all = Cutout.SIDE * Cutout.SIDE;
                        for (int i = 0; i < all; i++) {
                            cut.setRGB(i % Cutout.SIDE, i / Cutout.SIDE, new java.awt.Color(thing.colours()[i], thing.colours()[all + i], thing.colours()[2 * all + i]).getRGB());
                        }
                        javax.imageio.ImageIO.write(cut, "png", new java.io.File(System.getProperty("cut")));
                    }
                    long[] began = {System.nanoTime()};
                    byte[] spots = Statue.make(thing.colours(), Cutout.SIDE, Integer.getInteger("steps", Sculptor.STEPS), 1,
                            (stage, step) -> System.out.printf("%.1f s: %s %d%n", (System.nanoTime() - began[0]) / 1e9, stage, step));
                    System.out.printf("%.1f s in all%n", (System.nanoTime() - began[0]) / 1e9);
                    java.nio.file.Files.write(Path.of(System.getProperty("out")), spots);
                }
                default -> throw new IllegalArgumentException(part);
            }
            System.out.printf("%s took %.1f s%n", part, (System.nanoTime() - start) / 1e9);
        }
        System.exit(0);
    }

    /** [3, rows, cols] from 0 to 1. */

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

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
                default -> throw new IllegalArgumentException(part);
            }
            System.out.printf("%s took %.1f s%n", part, (System.nanoTime() - start) / 1e9);
        }
        System.exit(0);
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

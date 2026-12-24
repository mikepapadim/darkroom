package darkroom;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;

import ai.beestream.jitnn.Tensor;

/** Compares each network with the numbers that trial/ref/ref.py wrote. Arguments: text, look, paint, develop. */
final class Check {

    private static final Path TRIAL = Path.of(System.getProperty("trial", "trial"));
    private static final Path NUMBERS = TRIAL.resolve("ref/num");
    private static final int SIDE = 16;

    public static void main(String[] args) throws Exception {
        for (String part : args) {
            long start = System.nanoTime();
            switch (part) {
                case "text" -> {
                    var reader = new PromptReader(Path.of(System.getProperty("user.home"), ".langchain4j/models/unsloth_Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf"), TRIAL.resolve("ref/tok/tokenizer.json"));
                    String prompt = "A red fox standing in heavy rain on a mossy forest path at dusk";
                    String ids = String.join(" ", java.util.Arrays.stream(reader.numbers(prompt)).mapToObj(String::valueOf).toList());
                    System.out.println("same words: " + ids.equals(Files.readString(NUMBERS.resolve("ids.txt")).strip()));
                    float[] mine = reader.read(prompt).toFloatArray();
                    float[] theirs = numbers("prompt.bin");
                    int words = reader.numbers(prompt).length * 7680;
                    compare("prompt, words", mine, theirs, 0, words);
                    compare("prompt, padding", mine, theirs, words, mine.length);
                }
                case "look" -> {
                    float level = Painter.levels(4, SIDE * SIDE)[0];
                    float[] mine = painter().look(noise(), prompt(), level, SIDE, SIDE).toFloatArray();
                    compare("first look", mine, numbers("look.bin"), 0, mine.length);
                }
                case "paint" -> {
                    float[] levels = Painter.levels(4, SIDE * SIDE);
                    System.out.println("levels " + java.util.Arrays.toString(levels));
                    Painter painter = painter();
                    float[] x = numbers("noise.bin");
                    for (int step = 0; step < 4; step++) {
                        long began = System.nanoTime();
                        float[] way = painter.look(Tensor.of(x, 1, SIDE * SIDE, 128), prompt(), levels[step], SIDE, SIDE).toFloatArray();
                        for (int i = 0; i < x.length; i++) {
                            x[i] += (levels[step + 1] - levels[step]) * way[i];
                        }
                        System.out.printf("step %d: %.0f ms%n", step + 1, (System.nanoTime() - began) / 1e6);
                    }
                    compare("clean picture", x, numbers("clean.bin"), 0, x.length);
                }
                case "develop" -> {
                    float[] mine = new Developer(TRIAL.resolve("weights/vae.safetensors")).develop(numbers("clean.bin"), SIDE, SIDE);
                    compare("pixels", mine, numbers("pixels.bin"), 0, mine.length);
                }
                default -> throw new IllegalArgumentException(part);
            }
            System.out.printf("%s took %.1f s%n", part, (System.nanoTime() - start) / 1e9);
        }
        System.exit(0);
    }

    private static Painter painter() throws IOException {
        return new Painter(TRIAL.resolve("weights/klein-q4km.gguf"));
    }

    private static Tensor noise() throws IOException {
        return Tensor.of(numbers("noise.bin"), 1, SIDE * SIDE, 128);
    }

    private static Tensor prompt() throws IOException {
        return Tensor.of(numbers("prompt.bin"), 1, PromptReader.LENGTH, 7680);
    }

    private static float[] numbers(String name) throws IOException {
        var bytes = ByteBuffer.wrap(Files.readAllBytes(NUMBERS.resolve(name))).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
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

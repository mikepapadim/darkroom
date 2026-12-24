package darkroom;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.Random;

import javax.imageio.ImageIO;

import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/** From a prompt to a PNG: java darkroom.Print side seed file.png "prompt". */
final class Print {

    private static final Path TRIAL = Path.of(System.getProperty("trial", "trial"));

    public static void main(String[] args) throws Exception {
        int side = Integer.parseInt(args[0]) / 16;
        int patches = side * side;
        Path latent = Path.of(args[2] + ".latent");
        if (args.length == 3) { // only develop again
            var bytes = java.nio.ByteBuffer.wrap(java.nio.file.Files.readAllBytes(latent)).asFloatBuffer();
            float[] saved = new float[bytes.remaining()];
            bytes.get(saved);
            develop(saved, side, args[2]);
            System.exit(0);
        }
        long start = System.nanoTime();
        var reader = new PromptReader(Path.of(System.getProperty("user.home"), ".langchain4j/models/unsloth_Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf"), TRIAL.resolve("ref/tok/tokenizer.json"));
        float[] prompt = reader.read(args[3]).toFloatArray();
        reader.release();
        JitnnRuntime.reset();
        start = lap("prompt", start);

        var painter = new Painter(TRIAL.resolve("weights/klein-q4km.gguf"));
        var random = new Random(Long.parseLong(args[1]));
        float[] x = new float[patches * Painter.CHANNELS];
        for (int i = 0; i < x.length; i++) {
            x[i] = (float) random.nextGaussian();
        }
        Tensor read = Tensor.persistent(Tensor.of(prompt, 1, PromptReader.LENGTH, prompt.length / PromptReader.LENGTH));
        float[] levels = Painter.levels(4, patches);
        for (int step = 0; step < 4; step++) {
            float[] way = painter.look(Tensor.of(x, 1, patches, Painter.CHANNELS), read, levels[step], side, side).toFloatArray();
            for (int i = 0; i < x.length; i++) {
                x[i] += (levels[step + 1] - levels[step]) * way[i];
            }
            start = lap("step " + (step + 1), start);
            if (Boolean.getBoolean("jitnn.profile") && step == 1) {
                JitnnRuntime.kernelBreakdown().entrySet().stream().sorted((a, b) -> Long.compare(b.getValue()[0], a.getValue()[0])).limit(16)
                        .forEach(e -> System.out.println("  " + e.getKey() + " " + java.util.Arrays.toString(e.getValue())));
                System.exit(0);
            }
        }
        painter.release();
        JitnnRuntime.reset();

        var bytes = java.nio.ByteBuffer.allocate(4 * x.length);
        bytes.asFloatBuffer().put(x);
        java.nio.file.Files.write(latent, bytes.array());
        develop(x, side, args[2]);
        System.exit(0);
    }

    private static void develop(float[] x, int side, String file) throws Exception {
        long start = System.nanoTime();
        float[] rgb = new Developer(TRIAL.resolve("weights/vae.safetensors")).develop(x, side, side);
        lap("develop", start);
        int size = side * 16;
        var picture = new BufferedImage(size, size, BufferedImage.TYPE_INT_RGB);
        for (int i = 0; i < size * size; i++) {
            int colour = 0;
            for (int c = 0; c < 3; c++) {
                colour = colour << 8 | Math.clamp(Math.round((rgb[c * size * size + i] + 1) * 127.5f), 0, 255);
            }
            picture.setRGB(i % size, i / size, colour);
        }
        ImageIO.write(picture, "png", Path.of(file).toFile());
    }

    private static long lap(String what, long start) {
        long now = System.nanoTime();
        System.out.printf("%s: %.0f ms%n", what, (now - start) / 1e6);
        return now;
    }
}

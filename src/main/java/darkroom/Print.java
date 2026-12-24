package darkroom;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Random;

import javax.imageio.IIOImage;
import javax.imageio.ImageIO;
import javax.imageio.ImageTypeSpecifier;
import javax.imageio.metadata.IIOMetadataNode;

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
        write(image(rgb, side * 16), Path.of(file), "", 0);
    }

    private static long lap(String what, long start) {
        long now = System.nanoTime();
        System.out.printf("%s: %.0f ms%n", what, (now - start) / 1e6);
        return now;
    }

    static BufferedImage image(float[] rgb, int size) {
        var picture = new BufferedImage(size, size, BufferedImage.TYPE_INT_RGB);
        int all = size * size;
        for (int i = 0; i < all; i++) {
            picture.setRGB(i % size, i / size, colour(rgb[i], rgb[all + i], rgb[2 * all + i]));
        }
        return picture;
    }

    /** Colours from -1 to 1. */
    static int colour(float red, float green, float blue) {
        return level(red) << 16 | level(green) << 8 | level(blue);
    }

    private static int level(float v) {
        return Math.clamp(Math.round((v + 1) * 127.5f), 0, 255);
    }

    /** A PNG that says in itself that a computer made it, and from which words. */
    static void write(BufferedImage image, Path file, String prompt, long seed) throws IOException {
        var writer = ImageIO.getImageWritersByFormatName("png").next();
        var data = writer.getDefaultImageMetadata(ImageTypeSpecifier.createFromRenderedImage(image), null);
        var root = new IIOMetadataNode("javax_imageio_png_1.0");
        var texts = new IIOMetadataNode("iTXt");
        for (String[] pair : new String[][] {{"Software", "Darkroom"}, {"Source", "AI-generated image, FLUX.2 klein 4B"}, {"Description", prompt}, {"Seed", String.valueOf(seed)}}) {
            var text = new IIOMetadataNode("iTXtEntry");
            text.setAttribute("keyword", pair[0]);
            text.setAttribute("compressionFlag", "FALSE");
            text.setAttribute("compressionMethod", "0");
            text.setAttribute("languageTag", "en");
            text.setAttribute("translatedKeyword", pair[0]);
            text.setAttribute("text", pair[1]);
            texts.appendChild(text);
        }
        root.appendChild(texts);
        data.mergeTree("javax_imageio_png_1.0", root);
        try (var out = ImageIO.createImageOutputStream(file.toFile())) {
            writer.setOutput(out);
            writer.write(new IIOImage(image, null, data));
        } finally {
            writer.dispose();
        }
    }
}

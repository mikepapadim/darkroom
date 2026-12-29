package darkroom;

import java.awt.image.BufferedImage;
import java.awt.image.DataBufferInt;
import java.io.IOException;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Random;
import java.util.stream.IntStream;

import javax.imageio.ImageIO;
import javax.imageio.metadata.IIOMetadataNode;

import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/** From a prompt to a PNG: java darkroom.Print side seed file.png "prompt". */
final class Print {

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
        var reader = new PromptReader(Files.READER.path(), Files.TOKENIZER.path());
        float[] prompt = reader.read(args[3]).toFloatArray();
        reader.release();
        JitnnRuntime.reset();
        start = lap("prompt", start);

        var painter = new Painter(Files.PAINTER.path());
        var random = new Random(Long.parseLong(args[1]));
        float[] x = new float[patches * Painter.CHANNELS];
        for (int i = 0; i < x.length; i++) {
            x[i] = (float) random.nextGaussian();
        }
        Tensor read = Tensor.persistent(Tensor.of(prompt, 1, PromptReader.LENGTH, prompt.length / PromptReader.LENGTH));
        float[] levels = Painter.levels(4, patches);
        for (int step = 0; step < 4; step++) {
            float[] way = painter.look(Tensor.of(x, 1, patches, Painter.CHANNELS), new Frame(side, side), read, levels[step]).toFloatArray();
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
        float[] rgb = new Developer(Files.DEVELOPER.path()).develop(x, side, side);
        lap("develop", start);
        write(image(rgb, new Frame(side, side)), Path.of(file), "", 0, FLUX);
    }

    private static long lap(String what, long start) {
        long now = System.nanoTime();
        System.out.printf("%s: %.0f ms%n", what, (now - start) / 1e6);
        return now;
    }

    static BufferedImage image(float[] rgb, Frame frame) {
        var picture = new BufferedImage(frame.width(), frame.height(), BufferedImage.TYPE_INT_RGB);
        int all = frame.width() * frame.height();
        int[] pixels = ((DataBufferInt) picture.getRaster().getDataBuffer()).getData();
        IntStream.range(0, all).parallel().forEach(i -> pixels[i] = colour(rgb[i], rgb[all + i], rgb[2 * all + i]));
        return picture;
    }

    /** A copy in which each pixel is the mean of a square of so many pixels. */
    static BufferedImage smaller(BufferedImage image, int side) {
        var small = new BufferedImage(image.getWidth() / side, image.getHeight() / side, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < small.getHeight(); y++) {
            for (int x = 0; x < small.getWidth(); x++) {
                int red = 0;
                int green = 0;
                int blue = 0;
                for (int i = 0; i < side * side; i++) {
                    int rgb = image.getRGB(x * side + i % side, y * side + i / side);
                    red += rgb >> 16 & 255;
                    green += rgb >> 8 & 255;
                    blue += rgb & 255;
                }
                int all = side * side;
                small.setRGB(x, y, red / all << 16 | green / all << 8 | blue / all);
            }
        }
        return small;
    }

    /** Colours from -1 to 1. */
    static int colour(float red, float green, float blue) {
        return level(red) << 16 | level(green) << 8 | level(blue);
    }

    private static int level(float v) {
        return Math.clamp(Math.round((v + 1) * 127.5f), 0, 255);
    }

    /** The mark of the IPTC for pictures made by a trained model, which other programs look for. */
    private static final String MADE_BY_AI = """
            <?xpacket begin="\uFEFF" id="W5M0MpCehiHzreSzNTczkc9d"?>
            <x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
            <rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"
             Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/>
            </rdf:RDF></x:xmpmeta>
            <?xpacket end="r"?>""";

    /** What a picture says about itself: its words, its seed and its shape. */
    record Made(String words, long seed, Frame frame, boolean moss) {
    }

    /** Reads what {@link #write} has written, without the pixels. */
    static Made made(Path file) throws IOException {
        var reader = ImageIO.getImageReadersByFormatName("png").next();
        try (var in = ImageIO.createImageInputStream(file.toFile())) {
            reader.setInput(in, true);
            String words = "";
            long seed = 0;
            boolean moss = false;
            var texts = ((IIOMetadataNode) reader.getImageMetadata(0).getAsTree("javax_imageio_png_1.0")).getElementsByTagName("iTXtEntry");
            for (int i = 0; i < texts.getLength(); i++) {
                var text = (IIOMetadataNode) texts.item(i);
                switch (text.getAttribute("keyword")) {
                    case "Description" -> words = text.getAttribute("text");
                    case "Seed" -> seed = Long.parseLong(text.getAttribute("text"));
                    case "Source" -> moss = text.getAttribute("text").contains(MOSS);
                    default -> {
                    }
                }
            }
            return new Made(words, seed, new Frame(reader.getHeight(0) / Frame.PATCH, reader.getWidth(0) / Frame.PATCH), moss);
        } finally {
            reader.dispose();
        }
    }

    static final String FLUX = "FLUX.2 klein 4B";
    static final String MOSS = "MOSS-Image";

    /**
     * A PNG that says in itself that a computer made it, with which networks, and from which words.
     *
     * @param networks {@link #FLUX} or {@link #MOSS}, and what else had a part in it
     */
    static void write(BufferedImage image, Path file, String prompt, long seed, String networks) throws IOException {
        var texts = new LinkedHashMap<String, String>();
        texts.put("Software", "Darkroom");
        texts.put("Source", "AI-generated image, " + networks);
        texts.put("Description", prompt);
        texts.put("Seed", String.valueOf(seed));
        texts.put("XML:com.adobe.xmp", MADE_BY_AI);
        Png.write(image, texts, file);
    }
}

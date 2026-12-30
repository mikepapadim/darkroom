package darkroom;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;

import javax.imageio.ImageIO;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** What can be tested without the networks. check.sh compares those with the reference. */
class DarkroomTest {

    @Test
    void noiseLevelsAreThoseOfTheReference() {
        assertArrayEquals(new float[] {1, 0.95539076f, 0.8771342f, 0.7041117f, 0}, Painter.levels(4, 256), 1e-5f);
    }

    @Test
    void previewHasFourColoursForEachPatch() throws Exception {
        var image = new Preview().of(new float[6 * 128], 2, 3);
        assertEquals(6, image.getWidth());
        assertEquals(4, image.getHeight());
        assertEquals(image.getRGB(0, 0), image.getRGB(4, 2));
    }

    @Test
    void coloursStayInRange() {
        assertEquals(0x00ff80, Print.colour(-3, 3, 0.004f));
    }

    @Test
    void fileSaysWhereItComesFrom(@TempDir Path folder) throws Exception {
        Path file = folder.resolve("a.png");
        Print.write(new BufferedImage(336, 192, BufferedImage.TYPE_INT_RGB), file, "A fox, naïve", 7, Artist.MOSS.network);
        String bytes = new String(Files.readAllBytes(file), StandardCharsets.UTF_8);
        assertTrue(bytes.contains("AI-generated image") && bytes.contains("A fox, naïve"));
        assertTrue(bytes.contains("digitalsourcetype/trainedAlgorithmicMedia"));
        assertEquals(336, ImageIO.read(file.toFile()).getWidth());
        assertEquals(new Print.Made("A fox, naïve", 7, Frame.of(256, "wide"), Artist.MOSS), Print.made(file));
    }

    /** Pixels in several strips, with every kind of row: smooth, random, and alike. */
    @Test
    void writesAllPixels(@TempDir Path folder) throws Exception {
        var image = new BufferedImage(71, 150, BufferedImage.TYPE_INT_RGB);
        var random = new java.util.Random(1);
        for (int i = 0; i < 71 * 150; i++) {
            int y = i / 71;
            image.setRGB(i % 71, y, y < 50 ? (i % 71 * 3) << 16 | y << 8 : y < 110 ? random.nextInt(1 << 24) : 0x123456);
        }
        Path file = folder.resolve("a.png");
        Png.write(image, java.util.Map.of("Software", "Darkroom"), file);
        assertArrayEquals(image.getRGB(0, 0, 71, 150, null, 0, 71), ImageIO.read(file.toFile()).getRGB(0, 0, 71, 150, null, 0, 71));
    }

    @Test
    void enlargesUpTo16MillionPixels() {
        var wide = Frame.of(1024, "wide");
        assertTrue(Enlargement.fits(wide.height(), wide.width(), 4));
        assertTrue(Enlargement.fits(2048, 2048, 2));
        assertFalse(Enlargement.fits(2048, 2048, 4));
    }

    /** What happens to a tile must not happen to the picture, also if one tile covers all of it. */
    @Test
    void tilesAreCopies() {
        var picture = new float[3 * 16 * 32];
        Enlargement.cut(picture, 3, 16, 32, new Enlargement.Tile(0, 0, 16, 32))[5] = 1;
        assertEquals(0, picture[5]);
    }

    /** Tiles of one size cover the picture and overlap; where they do, they make one even picture again. */
    @Test
    void tilesCoverThePicture() {
        for (int[] size : new int[][] {{1024, 1024}, {2048, 2048}, {3072, 5376}, {496, 1344}}) {
            var tiles = Enlargement.tiles(size[0], size[1]);
            var seen = new int[size[0] / 8][size[1] / 8];
            for (var tile : tiles) {
                assertEquals(tiles.getFirst().rows(), tile.rows());
                assertEquals(tiles.getFirst().cols(), tile.cols());
                assertTrue(tile.rows() <= 1120 && tile.cols() <= 1120 && tile.top() % 16 == 0 && tile.left() % 16 == 0);
                var points = tile.points();
                for (int i = 0; i < points.rows() * points.cols(); i++) {
                    seen[points.top() + i / points.cols()][points.left() + i % points.cols()]++;
                }
            }
            for (int[] row : seen) {
                assertTrue(java.util.Arrays.stream(row).allMatch(n -> n > 0));
            }
        }
    }

    @Test
    void shapesGrowWithoutChanging() {
        assertEquals(1344, Frame.of(1024, "wide").width());
        assertEquals(768, Frame.of(1024, "wide").height());
        for (String shape : new String[] {"wide", "tall", "square"}) {
            assertEquals(Frame.of(1024, shape), Frame.of(512, shape).large());
            assertTrue(Frame.of(1024, shape).patches() <= 64 * 64);
        }
        assertEquals(new Frame(64, 64), Frame.of(1024, null));
    }

    /** The server breaks off twice, falls silent once, and then serves the rest. */
    @Test
    void downloadsGoOnAfterABreak(@TempDir Path folder) throws Exception {
        var bytes = new byte[300_000];
        new java.util.Random(1).nextBytes(bytes);
        var calls = new java.util.concurrent.atomic.AtomicInteger();
        var server = com.sun.net.httpserver.HttpServer.create(new java.net.InetSocketAddress("127.0.0.1", 0), 0);
        server.setExecutor(java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor());
        server.createContext("/", call -> {
            int from = Integer.parseInt(call.getRequestHeaders().getFirst("Range").replaceAll("\\D", ""));
            int time = calls.incrementAndGet();
            call.sendResponseHeaders(206, bytes.length - from);
            var out = call.getResponseBody();
            out.write(bytes, from, time > 3 ? bytes.length - from : 50_000);
            out.flush();
            if (time == 3) {
                java.util.concurrent.locks.LockSupport.parkNanos(5_000_000_000L);
            }
            call.close();
        });
        server.start();
        try {
            var address = java.net.URI.create("http://127.0.0.1:" + server.getAddress().getPort() + "/file");
            Path part = folder.resolve("file.part");
            long start = System.nanoTime();
            darkroom.Files.fetch(address, part, bytes.length, share -> {
            }, 10, 500);
            assertArrayEquals(bytes, Files.readAllBytes(part));
            assertEquals(4, calls.get());
            assertTrue(System.nanoTime() - start < 4_000_000_000L);
        } finally {
            server.stop(0);
        }
    }

    @Test
    void knowsThePictureBefore() {
        var small = new Frame(32, 32);
        assertEquals(new Studio.Story("A fox (red)", 7, 512, 512, null, false, "moss"), Studio.Story.of(new Print.Made("A fox (red)", 7, small, Artist.MOSS)));
        assertEquals(new Studio.Story("Make it\nwinter", 7, 512, 512, "1-4.png", false, "flux"), Studio.Story.of(new Print.Made("Make it\nwinter (a change of 1-4.png)", 7, small, Artist.FLUX_2)));
        assertEquals("1-4.png", Studio.Story.of(new Print.Made("A fox (a larger print of 1-4.png)", 7, small, Artist.FLUX_2)).from());
        assertEquals("1-4.png", Studio.Story.of(new Print.Made("A fox (an enlargement of 1-4.png)", 7, small, Artist.FLUX_2)).from());
    }

    @Test
    void refusesSexualPromptsOnly() {
        assertTrue(Studio.refused("a Naked man"));
        assertFalse(Studio.refused("a red fox in Essex, sextant on a table"));
    }

    @Test
    void knowsAFullGpu() {
        assertTrue(Studio.full(new RuntimeException("running 840 operators: TornadoOutOfMemoryException: Unable to allocate 19.0 MiB")));
        assertTrue(Studio.full(new RuntimeException("x", new OutOfMemoryError())));
        assertFalse(Studio.full(new RuntimeException((String) null)));
    }

    @Test
    void readsTheGpuOfAMac() {
        var gpu = Mac.gpu("\"PerformanceStatistics\" = {\"Alloc system memory\"=2784673792,\"Tiler Utilization %\"=4,\"Device Utilization %\"=37,\"In use system memory (driver)\"=0,\"In use system memory\"=930775040}");
        assertEquals(0.37, gpu.load(), 1e-9);
        assertEquals(930775040, gpu.memory());
        assertTrue(Double.isNaN(Mac.gpu("").load()) && Double.isNaN(Mac.gpu("").memory()));
    }

    @Test
    void findsTheNewestCudnnForTheToolkit(@TempDir Path installed) throws Exception {
        for (String folder : new String[] {"v8.9/bin/13.0/x64", "v9.3/bin/13.0/x64", "v9.29/bin/12.9/x64", "v9.29/bin/13.5/x64", "v9.29/bin/13.5/arm64"}) {
            Files.createFile(Files.createDirectories(installed.resolve(folder)).resolve("cudnn64_9.dll"));
        }
        assertEquals(installed.resolve("v9.29/bin/13.5/x64").toString(), Windows.cudnn(installed, "13"));
        assertEquals(installed.resolve("v9.29/bin/12.9/x64").toString(), Windows.cudnn(installed, "12"));
        assertEquals("", Windows.cudnn(installed.resolve("none"), "13"));
    }

    @Test
    void onlyTakesNamesOfPictures() {
        assertTrue(Studio.named("1798137014535-4.png"));
        assertFalse(Studio.named("../1798137014535-4.png"));
        assertFalse(Studio.named("patches"));
    }

    @Test
    void mossStartsFromPureNoiseAndEndsClean() {
        org.junit.jupiter.api.Assertions.assertArrayEquals(new float[] {1, 0.91f, 0.717f, 0.024f, 0}, MossPainter.levels(4), 1e-6f); // as the publishers' scheduler
    }

    @Test
    void repaintsOnlyThePart() {
        var frame = Frame.of(256, "wide");
        var mask = new StringBuilder("0".repeat(frame.patches()));
        int middle = 6 * frame.cols() + 10;
        mask.setCharAt(middle, '1');
        float[] share = Repaint.share(mask.toString(), frame);
        assertEquals(1, share[middle]);
        assertEquals(2 / 3f, share[middle + 1], 1e-6);
        assertEquals(1 / 3f, share[middle - 2 * frame.cols()], 1e-6);
        assertEquals(0, share[middle + 3]);

        var known = new float[frame.patches() * 2];
        var noise = new float[known.length];
        var x = new float[known.length];
        java.util.Arrays.fill(known, 4);
        java.util.Arrays.fill(noise, 8);
        Repaint.hold(x, noise, known, share, 0.25f);
        assertEquals(5, x[0]);
        assertEquals(0, x[2 * middle]);
        float[] seen = Repaint.hole(known, share);
        assertEquals(0, seen[2 * middle + 1]);
        assertEquals(4, seen[2 * middle + 2]);

        var before = new java.awt.image.BufferedImage(frame.width(), frame.height(), java.awt.image.BufferedImage.TYPE_INT_RGB);
        var after = new java.awt.image.BufferedImage(frame.width(), frame.height(), java.awt.image.BufferedImage.TYPE_INT_RGB);
        before.setRGB(3, 3, 0x123456);
        for (int y = 0; y < frame.height(); y++) {
            for (int c = 0; c < frame.width(); c++) {
                after.setRGB(c, y, 0xffffff);
            }
        }
        var joined = Repaint.join(before, after, share, frame);
        assertEquals(0x123456, joined.getRGB(3, 3) & 0xffffff);
        assertEquals(0, joined.getRGB(frame.width() - 1, frame.height() - 1) & 0xffffff);
        assertEquals(250, joined.getRGB(10 * 16 + 8, 6 * 16 + 8) & 0xff, 1); // half a pixel from the middle of the patch
    }

    @Test
    void repaintNeedsAPartOfThePicture() {
        var frame = Frame.of(256, "square");
        assertNull(Repaint.share("0".repeat(frame.patches()), frame));
        assertNull(Repaint.share("1", frame));
        assertNull(Repaint.share("2" + "1".repeat(frame.patches() - 1), frame));
        assertEquals("Fill the grey area with a red boat. Keep everything else as it is.", Repaint.ask("a red boat. "));
        assertTrue(Repaint.ask(Repaint.NOTHING).contains("as if nothing had been there"));
    }

    @Test
    void filmGoesFromOnePictureToTheOther() {
        double before = 0;
        for (int i = 0; i < Morph.BETWEEN; i++) {
            assertTrue(Morph.part(i) > before);
            before = Morph.part(i);
        }
        assertTrue(before < 1);
        assertEquals(0.5, Morph.part(Morph.BETWEEN / 2));

        var random = new java.util.Random(1);
        var a = new float[10_000];
        var b = new float[10_000];
        for (int i = 0; i < a.length; i++) {
            a[i] = (float) random.nextGaussian();
            b[i] = (float) random.nextGaussian();
        }
        assertArrayEquals(a, Morph.arc(a, b, 0), 1e-6f);
        assertArrayEquals(b, Morph.arc(a, b, 1), 1e-6f);
        assertArrayEquals(a, Morph.arc(a, a, 0.3), 1e-5f);
        double loud = 0;
        double line = 0;
        for (float v : Morph.arc(a, b, 0.5)) {
            loud += v * v / a.length;
        }
        for (float v : Morph.line(a, b, 0.5)) {
            line += v * v / a.length;
        }
        assertEquals(1, loud, 0.05);
        assertEquals(0.5, line, 0.05);
    }

    @Test
    void largePicturesAreRepaintedInAWindow() {
        var large = Frame.of(1024, "square");
        var share = new float[large.patches()];
        share[60 * 64 + 5] = 1;
        var window = Repaint.window(share, large);
        assertEquals(new Repaint.Window(16, 0, new Frame(48, 48), large), window);
        assertEquals(1, window.cut(share)[(60 - 16) * 48 + 5]);

        var table = new float[large.patches() * 2];
        for (int i = 0; i < table.length; i++) {
            table[i] = i;
        }
        assertArrayEquals(table, window.paste(table, window.cut(table)));
        var pasted = window.paste(table, new float[48 * 48 * 2]);
        assertEquals(table[15 * 64 * 2], pasted[15 * 64 * 2]);
        assertEquals(0, pasted[17 * 64 * 2]);
        assertEquals(table[(17 * 64 + 48) * 2], pasted[(17 * 64 + 48) * 2]);

        share[5] = 1; // from the top to the bottom
        assertNull(Repaint.window(share, large));
        var small = Frame.of(768, "square");
        assertNull(Repaint.window(new float[small.patches()], small));
        var wide = Frame.of(1024, "wide");
        var all = new float[wide.patches()];
        all[70] = all[47 * 84 + 70] = 1;
        assertEquals(new Repaint.Window(0, 36, new Frame(48, 48), wide), Repaint.window(all, wide));
    }

    @Test
    void smallCopiesAreMeans() {
        var image = new java.awt.image.BufferedImage(5, 4, java.awt.image.BufferedImage.TYPE_INT_RGB);
        image.setRGB(0, 0, 0xff0004);
        image.setRGB(3, 1, 0x000800);
        var small = Print.smaller(image, 2);
        assertEquals(2, small.getWidth());
        assertEquals(2, small.getHeight());
        assertEquals(0x3f0001, small.getRGB(0, 0) & 0xffffff);
        assertEquals(0x000200, small.getRGB(1, 0) & 0xffffff);
    }

    @Test
    void unpacksNumbersOfSixBits() {
        var packed = java.nio.ByteBuffer.allocate(210).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        packed.putShort(208, Float.floatToFloat16(0.5f));
        for (int i = 0; i < 16; i++) {
            packed.put(192 + i, (byte) (i - 3));
        }
        int number = 128 + 64 + 5; // in the second half, its third quarter: the high bits of the first bytes there
        packed.put(64 + 5, (byte) 0xA7);
        packed.put(128 + 32 + 5, (byte) 0b00_10_00_01);
        var numbers = new float[256];
        Weights.unpack(packed, 0, numbers, 0);
        assertEquals(0.5f * (number / 16 - 3) * (0x2A - 32), numbers[number]);
        assertEquals(0.5f * (128 / 16 - 3) * (0x17 - 32), numbers[128 + 5]);
        assertEquals(0.5f * -3 * -32, numbers[0]);
    }

    @Test
    void addsUpAllProducts() {
        var a = new float[19];
        var b = new float[19];
        float sum = 0;
        for (int i = 0; i < a.length; i++) {
            a[i] = i + 1;
            b[i] = i % 3 - 1;
            sum += a[i] * b[i];
        }
        assertEquals(sum, Weights.product(a, b));
    }

    @Test
    void networksStayOnlyWithRoomForAll() {
        assertTrue(Gpu.fits(7e9, "6GB"));
        assertFalse(Gpu.fits(6e9, "6GB"));
        assertFalse(Gpu.fits(7e9, "4GB"));
        assertFalse(Gpu.fits(Double.NaN, "6GB"));
        assertFalse(Gpu.has(null));
    }

    @Test
    void knowsHowItStarted() {
        var cache = java.util.List.of("-Xmx12g", "-XX:AOTCache=app.aot");
        assertEquals("native", Monitor.mode("runtime", java.util.List.of(), ""));
        assertEquals("Leyden", Monitor.mode(null, cache, "mixed mode, sharing"));
        assertEquals("JVM", Monitor.mode(null, cache, "mixed mode"));
        assertEquals("JVM", Monitor.mode(null, java.util.List.of("-XX:AOTCacheOutput=app.aot"), "mixed mode, sharing"));
    }

    @Test
    void sharesTheEnergyAmongThePictures() {
        var registry = new io.micrometer.core.instrument.simple.SimpleMeterRegistry();
        var monitor = new Monitor(registry);
        assertTrue(Double.isNaN(monitor.energy())); // before it has found the GPU
        monitor.start(null);
        monitor.stepped(250_000_000);
        monitor.used(3000, 4);
        assertEquals(0.25, registry.get("darkroom.paint.step.last").gauge().value());
        var energy = registry.find("darkroom.picture.energy").gauge(); // only with a GPU of NVIDIA
        assertTrue(energy == null || energy.value() == 750);
    }

    /** JBang compiles only what Demo.java lists; the build with Maven does not notice when something is missing there. */
    @Test
    void jbangKnowsAllSources() throws IOException {
        String demo = java.nio.file.Files.readString(Path.of("Demo.java"));
        try (var sources = java.nio.file.Files.list(Path.of("src/main/java/darkroom"))) {
            var missing = sources.map(source -> source.getFileName().toString()).filter(name -> !name.equals("Check.java") && !name.equals("NativeImage.java"))
                    .filter(name -> !demo.contains("//SOURCES src/main/java/darkroom/" + name)).toList();
            assertEquals(java.util.List.of(), missing);
        }
    }

    /** A grey ball with a green belt before a wall, whose light fades to one side, and its shadow. */
    private static float[] ball(int rows, int cols, float[] wall) {
        var colours = new float[3 * rows * cols];
        for (int i = 0; i < colours.length; i++) {
            int row = i / cols % rows;
            int col = i % cols;
            double away = Math.hypot(row - 100, col - 160);
            float light = .8f + .2f * col / cols;
            if (row > 150 && row < 170 && Math.abs(col - 160) < 90) {
                light *= .6f;
            }
            colours[i] = away < 60 ? .2f + .6f * row / rows : wall[i / (rows * cols)] * light;
        }
        return colours;
    }

    @Test
    void cutsTheThingOutAndLeavesItsShadow() {
        var thing = Cutout.cut(ball(200, 320, new float[] {.1f, .8f, .15f}), 200, 320);
        // the ball goes from row 40 to 160 and from column 100 to 220
        assertArrayEquals(new double[] {100 / 320., 40 / 200., 220 / 320., 160 / 200.}, thing.box(), .012);
        int side = Cutout.SIDE;
        int middle = side / 2 * side + side / 2;
        assertEquals(.5f, thing.colours()[middle], .02f);
        assertEquals(.5f, thing.colours()[side * side + middle], .02f);
        double radius = side / 2.0 / 1.2;
        for (int i = 0; i < side * side; i++) {
            double away = Math.hypot(i / side - side / 2.0, i % side - side / 2.0) - radius;
            if (away > 4 * 1024 / 144.) { // three pixels of the picture, as far as Lanczos reaches, and one for the steps of the edge
                assertEquals(0, thing.colours()[i] + thing.colours()[side * side + i] + thing.colours()[2 * side * side + i], .02, "black around the thing, " + away);
            }
        }
    }

    @Test
    void takesTheLightOfTheWallOffTheEdge() {
        for (var wall : java.util.List.of(new float[] {.1f, .8f, .15f}, new float[] {.1f, .15f, .8f}, new float[] {.8f, .1f, .8f})) {
            float[] colours = ball(200, 320, wall);
            for (int i = 0; i < 200 * 320; i++) {
                double away = Math.hypot(i / 320 - 100, i % 320 - 160);
                for (int c = 0; c < 3; c++) {
                    if (away > 56 && away < 60) {
                        colours[c * 200 * 320 + i] += .3f * wall[c];
                    }
                }
            }
            float[] cut = Cutout.cut(colours, 200, 320).colours();
            int all = Cutout.SIDE * Cutout.SIDE;
            for (int i = 0; i < all; i++) {
                float least = Math.min(cut[i], Math.min(cut[all + i], cut[2 * all + i]));
                float most = Math.max(cut[i], Math.max(cut[all + i], cut[2 * all + i]));
                assertEquals(least, most, .06, "the ball is grey");
            }
        }
    }

    @Test
    void doesNotCutWithoutAWallOrAThing() {
        assertNull(Cutout.cut(ball(200, 320, new float[] {.7f, .7f, .7f}), 200, 320));
        var empty = new float[3 * 100 * 100];
        java.util.Arrays.fill(empty, 100 * 100, 2 * 100 * 100, .8f);
        assertNull(Cutout.cut(empty, 100, 100));
    }

    @Test
    void theWallHasAColourThatThePictureLacks() {
        var leaf = new float[3 * 64 * 64];
        java.util.Arrays.fill(leaf, 64 * 64, 2 * 64 * 64, .7f);
        assertEquals(Cutout.Wall.BLUE, Cutout.Wall.least(leaf));
        assertEquals(Cutout.Wall.GREEN, Cutout.Wall.least(new float[3 * 64 * 64]));
    }

    @Test
    void pointsAreSharedOutEvenly() {
        float[] logits = {0, (float) Math.log(2), Float.NEGATIVE_INFINITY, (float) Math.log(5), -40, -40, -40, -40};
        for (double start : new double[] {0.01, .5, .99}) {
            int[] some = Caster.share(logits, 800, start);
            assertEquals(800, java.util.Arrays.stream(some).sum());
            assertEquals(100, some[0], 1);
            assertEquals(200, some[1], 1);
            assertEquals(0, some[2]);
            assertEquals(500, some[3], 1);
        }
    }

    @Test
    void sculptingStartsFromPureNoiseAndEndsClean() {
        float[] levels = Sculptor.levels(20);
        assertEquals(1, levels[0]);
        assertEquals(0, levels[20]);
        assertEquals(.75f, levels[10], 1e-6f); // the middle, shifted by 3
    }

    @Test
    void placesOfTheIdeaFillTheCube() throws IOException {
        try (var in = Sculptor.class.getResourceAsStream("/places.bin")) {
            var points = ByteBuffer.wrap(in.readAllBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            assertEquals(3 * Sculptor.ROWS, points.remaining());
            var eighths = new int[8];
            for (int i = 0; i < Sculptor.ROWS; i++) {
                eighths[(points.get(3 * i) < .5 ? 0 : 1) + (points.get(3 * i + 1) < .5 ? 0 : 2) + (points.get(3 * i + 2) < .5 ? 0 : 4)]++;
            }
            for (int points8 : eighths) {
                assertEquals(Sculptor.ROWS / 8, points8);
            }
        }
    }
}

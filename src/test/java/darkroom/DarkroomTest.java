package darkroom;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.awt.image.BufferedImage;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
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
        Print.write(new BufferedImage(336, 192, BufferedImage.TYPE_INT_RGB), file, "A fox, naïve", 7, true);
        String bytes = new String(Files.readAllBytes(file), StandardCharsets.UTF_8);
        assertTrue(bytes.contains("AI-generated image") && bytes.contains("A fox, naïve"));
        assertTrue(bytes.contains("digitalsourcetype/trainedAlgorithmicMedia"));
        assertEquals(336, ImageIO.read(file.toFile()).getWidth());
        assertEquals(new Print.Made("A fox, naïve", 7, Frame.of(256, "wide"), true), Print.made(file));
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
        assertEquals(new Studio.Story("A fox (red)", 7, 512, 512, null, false, true), Studio.Story.of(new Print.Made("A fox (red)", 7, small, true)));
        assertEquals(new Studio.Story("Make it\nwinter", 7, 512, 512, "1-4.png", false, false), Studio.Story.of(new Print.Made("Make it\nwinter (a change of 1-4.png)", 7, small, false)));
        assertEquals("1-4.png", Studio.Story.of(new Print.Made("A castle (a walk on from 1-4.png)", 7, small, false)).from());
        assertEquals("1-4.png", Studio.Story.of(new Print.Made("A fox (a larger print of 1-4.png)", 7, small, false)).from());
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
    void windowsOfAPanoramaFit() {
        for (int size : new int[] {256, 512, 768, 1024}) {
            for (String shape : new String[] {"wide", "tall", "square"}) {
                var frame = Frame.of(size, shape);
                var window = Panorama.window(frame.rows());
                assertTrue(window.patches() <= 64 * 64, window.toString());
                assertTrue(Panorama.known(window) <= frame.cols() && Panorama.known(window) < window.cols());
            }
        }
        assertEquals(new Frame(48, 84), Panorama.window(48));
    }

    @Test
    void theLightStaysWhenWalkingOn() {
        String lake = "A calm mountain lake with a small rowing boat, pine forest on the shore, golden evening light, soft mist, wide landscape photograph";
        String next = Panorama.next("a castle on a hill.", lake);
        assertEquals("a castle on a hill, golden evening light, soft mist, wide landscape photograph", next);
        assertEquals("a waterfall, golden evening light, soft mist, wide landscape photograph", Panorama.next("a waterfall", next));
        assertEquals("a harbour at night", Panorama.next("a harbour at night", next));
        assertEquals("a dog", Panorama.next("a dog", "A cat on the moon, a small flag"));
    }

    @Test
    void panoramasEnd() {
        for (int size : new int[] {256, 512, 768, 1024}) {
            for (String shape : new String[] {"wide", "tall", "square"}) {
                var picture = Frame.of(size, shape);
                assertTrue(picture.usual());
                var window = Panorama.window(picture.rows());
                int pieces = 0;
                while (!Panorama.ends(picture)) {
                    picture = new Frame(picture.rows(), picture.cols() + window.cols() - Panorama.known(window));
                    assertFalse(picture.usual(), picture.toString());
                    pieces++;
                }
                assertEquals(Panorama.PIECES, pieces, size + " " + shape);
            }
        }
    }

    @Test
    void panoramaGrowsWithoutChangingWhatIsThere() {
        int line = Painter.CHANNELS;
        float[] picture = numbered(2 * 3 * line, 0);
        float[] known = Panorama.end(picture, 2, 2);
        assertEquals(line, known[0]); // the first row from its second patch on
        assertEquals(4 * line, known[2 * line]);
        float[] noise = numbered(2 * 6 * line, 10_000);
        float[] window = noise.clone();
        Panorama.hold(window, noise, known, 2, 0, 1);
        assertArrayEquals(noise, window);
        Panorama.hold(window, noise, known, 2, 0, 0);
        float[] all = Panorama.append(picture, window, 2, 2, 0);
        assertEquals(2 * 7 * line, all.length);
        float[] loose = Panorama.append(picture, window, 2, 2, 1);
        assertEquals(2 * 7 * line, loose.length);
        assertEquals(picture[2 * line - 1], loose[2 * line - 1]);
        assertEquals(window[line], loose[2 * line]);
        for (int row = 0; row < 2; row++) {
            for (int i = 0; i < 7 * line; i++) {
                assertEquals(i < 3 * line ? picture[row * 3 * line + i] : noise[row * 6 * line + i - line], all[row * 7 * line + i]);
            }
        }
    }

    private static float[] numbered(int count, int from) {
        float[] numbers = new float[count];
        for (int i = 0; i < count; i++) {
            numbers[i] = from + i;
        }
        return numbers;
    }

    @Test
    void printsFadeIntoEachOther() {
        var dark = new BufferedImage(100, 2, BufferedImage.TYPE_INT_RGB);
        var light = new BufferedImage(80, 2, BufferedImage.TYPE_INT_RGB);
        for (int i = 0; i < 160; i++) {
            light.setRGB(i % 80, i / 80, 0xffffff);
        }
        var all = Panorama.append(dark, light, 40, 0);
        assertEquals(140, all.getWidth());
        assertEquals(0, all.getRGB(59, 1) & 0xffffff);
        assertEquals(0xffffff, all.getRGB(100, 0) & 0xffffff);
        assertEquals(128, all.getRGB(80, 0) & 255, 4);
    }
}

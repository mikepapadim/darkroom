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
        Print.write(new BufferedImage(336, 192, BufferedImage.TYPE_INT_RGB), file, "A fox, naïve", 7);
        String bytes = new String(Files.readAllBytes(file), StandardCharsets.UTF_8);
        assertTrue(bytes.contains("AI-generated image") && bytes.contains("A fox, naïve"));
        assertTrue(bytes.contains("digitalsourcetype/trainedAlgorithmicMedia"));
        assertEquals(336, ImageIO.read(file.toFile()).getWidth());
        assertEquals(new Print.Made("A fox, naïve", 7, Frame.of(256, "wide")), Print.made(file));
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

    @Test
    void knowsThePictureBefore() {
        var small = new Frame(32, 32);
        assertEquals(new Studio.Story("A fox (red)", 7, 512, 512, null, false), Studio.Story.of(new Print.Made("A fox (red)", 7, small)));
        assertEquals(new Studio.Story("Make it\nwinter", 7, 512, 512, "1-4.png", false), Studio.Story.of(new Print.Made("Make it\nwinter (a change of 1-4.png)", 7, small)));
        assertEquals("1-4.png", Studio.Story.of(new Print.Made("A fox (a larger print of 1-4.png)", 7, small)).from());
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
    void onlyTakesNamesOfPictures() {
        assertTrue(Studio.named("1798137014535-4.png"));
        assertFalse(Studio.named("../1798137014535-4.png"));
        assertFalse(Studio.named("patches"));
    }
}

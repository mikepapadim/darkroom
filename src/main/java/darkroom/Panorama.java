package darkroom;

import java.awt.image.BufferedImage;

/**
 * A picture that grows to the right. Each piece is painted in a window: its left part is the end of the picture so far, which the painter
 * sees and must not change, and the rest is new. Patches lie row by row, with 128 numbers each.
 */
final class Panorama {

    static final int PIECES = 8;

    private Panorama() {
    }

    /** The window for the next piece of a picture with so many rows: no wider than 7 to 4, and no more patches than a picture of 1024 x 1024. */
    static Frame window(int rows) {
        return new Frame(rows, Math.min(64 * 64 / rows, rows * 7 / 4) / 4 * 4);
    }

    /** How many columns of the window are known already. */
    static int known(Frame window) {
        return window.cols() / 3;
    }

    /** The last columns of a picture. */
    static float[] end(float[] picture, int rows, int cols) {
        int line = picture.length / rows;
        int wanted = cols * Painter.CHANNELS;
        var end = new float[rows * wanted];
        for (int row = 0; row < rows; row++) {
            System.arraycopy(picture, (row + 1) * line - wanted, end, row * wanted, wanted);
        }
        return end;
    }

    /** The known patches with as much noise as the rest of the window has at this level. At level 0 they are clean. */
    static void hold(float[] window, float[] noise, float[] known, int rows, float level) {
        int line = window.length / rows;
        int held = known.length / rows;
        for (int row = 0; row < rows; row++) {
            for (int i = 0; i < held; i++) {
                window[row * line + i] = (1 - level) * known[row * held + i] + level * noise[row * line + i];
            }
        }
    }

    /** The picture with the new columns of the window behind it. */
    static float[] append(float[] picture, float[] window, int rows, int known) {
        int line = picture.length / rows;
        int skipped = known * Painter.CHANNELS;
        int more = window.length / rows - skipped;
        var all = new float[rows * (line + more)];
        for (int row = 0; row < rows; row++) {
            System.arraycopy(picture, row * line, all, row * (line + more), line);
            System.arraycopy(window, row * (skipped + more) + skipped, all, row * (line + more) + line, more);
        }
        return all;
    }

    /** The same for pixels. Where both have some, the print fades from the old one to the new one, since the colours of two prints differ a little. */
    static BufferedImage append(BufferedImage print, BufferedImage window, int shared) {
        int from = print.getWidth() - shared;
        var all = new BufferedImage(from + window.getWidth(), print.getHeight(), BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < all.getHeight(); y++) {
            for (int x = 0; x < all.getWidth(); x++) {
                float share = Math.clamp((x - from + 0.5f) / shared, 0f, 1f);
                int before = x < print.getWidth() ? print.getRGB(x, y) : 0;
                int after = x >= from ? window.getRGB(x - from, y) : 0;
                all.setRGB(x, y, mix(before, after, share, 16) | mix(before, after, share, 8) | mix(before, after, share, 0));
            }
        }
        return all;
    }

    private static int mix(int before, int after, float share, int shift) {
        return Math.round((before >> shift & 255) * (1 - share) + (after >> shift & 255) * share) << shift;
    }
}

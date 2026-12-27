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

    /** Whether a picture has all its pieces: as many as can be, since it had one of the usual shapes. */
    static boolean ends(Frame picture) {
        var window = window(picture.rows());
        int start = picture.cols() - PIECES * (window.cols() - known(window));
        return start > 0 && new Frame(picture.rows(), start).usual();
    }

    /** How many columns of the window are known already. */
    static int known(Frame window) {
        return window.cols() / 3;
    }

    /**
     * How many of the known columns, the last ones, the painter may change, each a little more than the one before. Without them it cannot join
     * a mountain that ends at the edge to what it paints beside it. They replace the old ones.
     */
    static int loose(Frame window) {
        return known(window) / 2;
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

    /** Puts back the known patches, with as much noise as the rest of the window has at this level. The loose columns are mixed with what was painted. */
    static void hold(float[] window, float[] noise, float[] known, int rows, int loose, float level) {
        int line = window.length / rows;
        int held = known.length / rows;
        for (int row = 0; row < rows; row++) {
            for (int i = 0; i < held; i++) {
                int left = held / Painter.CHANNELS - i / Painter.CHANNELS;
                float share = left > loose ? 1 : (float) left / (loose + 1);
                window[row * line + i] = share * ((1 - level) * known[row * held + i] + level * noise[row * line + i]) + (1 - share) * window[row * line + i];
            }
        }
    }

    /** The picture with the new columns of the window behind it, and with the loose ones instead of its own. */
    static float[] append(float[] picture, float[] window, int rows, int known, int loose) {
        int old = picture.length / rows;
        int line = old - loose * Painter.CHANNELS;
        int skipped = (known - loose) * Painter.CHANNELS;
        int more = window.length / rows - skipped;
        var all = new float[rows * (line + more)];
        for (int row = 0; row < rows; row++) {
            System.arraycopy(picture, row * old, all, row * (line + more), line);
            System.arraycopy(window, row * (skipped + more) + skipped, all, row * (line + more) + line, more);
        }
        return all;
    }

    /** The same for pixels. Where both are the same picture, one print fades into the other, since their colours differ a little. */
    static BufferedImage append(BufferedImage print, BufferedImage window, int known, int loose) {
        int from = print.getWidth() - known;
        int shared = known - loose;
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

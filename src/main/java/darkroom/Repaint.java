package darkroom;

import java.awt.image.BufferedImage;

/**
 * A part of a picture that is painted anew, while the rest stays. The part is told patch by patch, and has a soft edge of two patches around it, in
 * which the new and the old are mixed: without it, a join would show.
 */
final class Repaint {

    private static final int EDGE = 2;

    /** Stands for no words. */
    static final String NOTHING = "Take this away";

    /** What the painter is asked. It sees the part as a grey hole, see {@link #hole}. */
    static String ask(String words) {
        String what = words.equals(NOTHING) ? "what is around it, as if nothing had been there" : words.replaceAll("[.\\s]+$", "");
        return "Fill the grey area with " + what + ". Keep everything else as it is.";
    }

    private Repaint() {
    }

    /**
     * How much of each patch is new, from 0 to 1.
     *
     * @param mask one character for each patch, row by row: 1 for what is to be painted, 0 for the rest
     * @return null if this is no part of such a picture
     */
    static float[] share(String mask, Frame frame) {
        if (mask.length() != frame.patches() || !mask.matches("[01]*1[01]*")) {
            return null;
        }
        int cols = frame.cols();
        var share = new float[mask.length()];
        for (int p = 0; p < share.length; p++) {
            if (mask.charAt(p) != '1') {
                continue;
            }
            int row = p / cols;
            int col = p % cols;
            for (int y = Math.max(0, row - EDGE); y <= Math.min(frame.rows() - 1, row + EDGE); y++) {
                for (int x = Math.max(0, col - EDGE); x <= Math.min(cols - 1, col + EDGE); x++) {
                    int away = Math.max(Math.abs(y - row), Math.abs(x - col));
                    share[y * cols + x] = Math.max(share[y * cols + x], 1 - (float) away / (EDGE + 1));
                }
            }
        }
        return share;
    }

    /**
     * The piece of a large picture that the painter works on: the part, and enough around it to see where it belongs. It has as many patches as a
     * picture of 768 x 768, so that with the earlier ones beside them the painter has no more to do than for a new picture of 1024 x 1024.
     */
    record Window(int top, int left, Frame frame, Frame whole) {

        /** This piece of a table with some numbers for each patch of the whole picture. */
        float[] cut(float[] table) {
            int numbers = table.length / whole.patches();
            int line = frame.cols() * numbers;
            var piece = new float[frame.rows() * line];
            for (int row = 0; row < frame.rows(); row++) {
                System.arraycopy(table, ((top + row) * whole.cols() + left) * numbers, piece, row * line, line);
            }
            return piece;
        }

        /** The table with this piece in its place. */
        float[] paste(float[] table, float[] piece) {
            int numbers = table.length / whole.patches();
            int line = frame.cols() * numbers;
            var all = table.clone();
            for (int row = 0; row < frame.rows(); row++) {
                System.arraycopy(piece, row * line, all, ((top + row) * whole.cols() + left) * numbers, line);
            }
            return all;
        }
    }

    private static final int WINDOW = 48;
    private static final int AROUND = 4;

    /** The window for a part, or null if the painter should see the whole picture: a small one, or one of which most is painted anew. */
    static Window window(float[] share, Frame whole) {
        int top = whole.rows();
        int left = whole.cols();
        int bottom = 0;
        int right = 0;
        for (int p = 0; p < share.length; p++) {
            if (share[p] > 0) {
                top = Math.min(top, p / whole.cols());
                bottom = Math.max(bottom, p / whole.cols() + 1);
                left = Math.min(left, p % whole.cols());
                right = Math.max(right, p % whole.cols() + 1);
            }
        }
        var frame = new Frame(Math.min(WINDOW, whole.rows()), Math.min(WINDOW, whole.cols()));
        if (frame.equals(whole) || tight(top, bottom, frame.rows(), whole.rows()) || tight(left, right, frame.cols(), whole.cols())) {
            return null;
        }
        return new Window(Math.clamp((top + bottom - frame.rows()) / 2, 0, whole.rows() - frame.rows()), Math.clamp((left + right - frame.cols()) / 2, 0, whole.cols() - frame.cols()), frame, whole);
    }

    private static boolean tight(int from, int to, int window, int whole) {
        return window < whole && to - from > window - 2 * AROUND;
    }

    /** The earlier picture as the painter sees it: with a grey hole where something new belongs, so that it knows the place. */
    static float[] hole(float[] known, float[] share) {
        var seen = known.clone();
        int numbers = seen.length / share.length;
        for (int i = 0; i < seen.length; i++) {
            if (share[i / numbers] == 1) {
                seen[i] = 0;
            }
        }
        return seen;
    }

    /** Puts back the patches that stay, with as much noise as the others have at this level. */
    static void hold(float[] x, float[] noise, float[] known, float[] share, float level) {
        int numbers = x.length / share.length;
        for (int i = 0; i < x.length; i++) {
            float part = share[i / numbers];
            if (part < 1) {
                x[i] = part * x[i] + (1 - part) * ((1 - level) * known[i] + level * noise[i]);
            }
        }
    }

    /** The new picture inside the part, and the very pixels of the old one outside. */
    static BufferedImage join(BufferedImage before, BufferedImage after, float[] share, Frame frame) {
        var all = new BufferedImage(after.getWidth(), after.getHeight(), BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < all.getHeight(); y++) {
            for (int x = 0; x < all.getWidth(); x++) {
                float part = at(share, frame, x, y);
                int was = before.getRGB(x, y);
                int is = after.getRGB(x, y);
                all.setRGB(x, y, part == 0 ? was : mix(was, is, part, 16) | mix(was, is, part, 8) | mix(was, is, part, 0));
            }
        }
        return all;
    }

    /** The share of a pixel, between those of the patches around it. */
    private static float at(float[] share, Frame frame, int x, int y) {
        float col = Math.clamp((x + 0.5f) / Frame.PATCH - 0.5f, 0, frame.cols() - 1);
        float row = Math.clamp((y + 0.5f) / Frame.PATCH - 0.5f, 0, frame.rows() - 1);
        int left = (int) col;
        int top = (int) row;
        int right = Math.min(left + 1, frame.cols() - 1);
        int bottom = Math.min(top + 1, frame.rows() - 1);
        float above = share[top * frame.cols() + left] * (left + 1 - col) + share[top * frame.cols() + right] * (col - left);
        float below = share[bottom * frame.cols() + left] * (left + 1 - col) + share[bottom * frame.cols() + right] * (col - left);
        return above * (top + 1 - row) + below * (row - top);
    }

    private static int mix(int was, int is, float part, int shift) {
        return Math.round((was >> shift & 255) * (1 - part) + (is >> shift & 255) * part) << shift;
    }
}

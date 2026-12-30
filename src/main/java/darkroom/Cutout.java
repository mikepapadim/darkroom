package darkroom;

import java.util.Arrays;
import java.util.stream.IntStream;

/**
 * Cuts a thing out of its picture. {@link Painter} has painted it again on black, where {@link Sight} and {@link Sculptor} want to see it. So only what is left
 * of the ground has to go, and the thing comes to the middle.
 */
final class Cutout {

    static final String WORDS = "Show only the main subject of this picture, complete, at the same place and seen from the same side, cut out on a pure black background. "
            + "Remove everything else, also the ground. Its colours stay the same as in the picture, without any shadow or coloured light on it. No text.";

    /** The side of what comes out, and how much of it the thing fills. */
    static final int SIDE = 1024;
    private static final double ROOM = 1.2;

    /**
     * @param colours the thing on black in the middle of a square, [3, {@link #SIDE}, {@link #SIDE}]
     * @param box     where it was in the picture: left, top, right and bottom, from 0 to 1
     */
    record Thing(float[] colours, double[] box) {
    }

    private Cutout() {
    }

    /**
     * @param colours the thing on black, [3, rows, cols] between 0 and 1
     * @return null if there is nothing, or if the picture is not black around it
     */
    static Thing cut(float[] colours, int rows, int cols) {
        int pixels = rows * cols;
        var light = new float[pixels];
        for (int i = 0; i < pixels; i++) {
            light[i] = Math.max(colours[i], Math.max(colours[pixels + i], colours[2 * pixels + i]));
        }
        int edge = Math.max(1, Math.min(rows, cols) / 64);
        double[] outside = IntStream.range(0, pixels).filter(i -> i / cols < edge || i / cols >= rows - edge || i % cols < edge || i % cols >= cols - edge)
                .mapToDouble(i -> light[i]).sorted().toArray();
        if (outside[outside.length / 2] > .1) {
            return null;
        }
        // the painter's black is up to 3 of 255
        var solid = new float[pixels];
        for (int i = 0; i < pixels; i++) {
            solid[i] = (float) step(light[i], .015, .05);
        }
        largest(solid, rows, cols);
        int top = rows, left = cols, bottom = -1, right = -1;
        for (int i = 0; i < pixels; i++) {
            if (solid[i] > .5f) {
                top = Math.min(top, i / cols);
                bottom = Math.max(bottom, i / cols);
                left = Math.min(left, i % cols);
                right = Math.max(right, i % cols);
            }
        }
        if (bottom - top < rows / 16 && right - left < cols / 16) {
            return null;
        }
        var alone = new float[colours.length];
        for (int i = 0; i < alone.length; i++) {
            alone[i] = colours[i] * solid[i % pixels];
        }
        double half = (Math.max(right - left, bottom - top) + 1) / 2.0 * ROOM;
        return new Thing(square(alone, rows, cols, (top + bottom + 1) / 2.0 - half, (left + right + 1) / 2.0 - half, 2 * half),
                new double[] {(double) left / cols, (double) top / rows, (right + 1.0) / cols, (bottom + 1.0) / rows});
    }

    private static double step(double x, double from, double to) {
        double t = Math.clamp((x - from) / (to - from), 0, 1);
        return t * t * (3 - 2 * t);
    }

    /** Crumbs that hang in the air go away: whatever is smaller than a fiftieth of the largest part. */
    private static void largest(float[] solid, int rows, int cols) {
        var part = new int[solid.length];
        var size = new int[solid.length + 1];
        var next = new int[solid.length];
        int parts = 0;
        int most = 0;
        for (int start = 0; start < solid.length; start++) {
            if (part[start] != 0 || solid[start] < .5f) {
                continue;
            }
            part[start] = ++parts;
            next[0] = start;
            int found = 1;
            for (int at = 0; at < found; at++) {
                int i = next[at];
                for (int side = 0; side < 4; side++) {
                    int row = i / cols + (side == 0 ? -1 : side == 1 ? 1 : 0);
                    int col = i % cols + (side == 2 ? -1 : side == 3 ? 1 : 0);
                    int j = row * cols + col;
                    if (row >= 0 && row < rows && col >= 0 && col < cols && part[j] == 0 && solid[j] >= .5f) {
                        part[j] = parts;
                        next[found++] = j;
                    }
                }
            }
            size[parts] = found;
            most = Math.max(most, found);
        }
        // the soft edge belongs to what it touches
        for (int i = 0; i < solid.length; i++) {
            if (solid[i] > 0 && solid[i] < .5f) {
                int near = 0;
                for (int row = Math.max(0, i / cols - 2); row <= Math.min(rows - 1, i / cols + 2); row++) {
                    for (int col = Math.max(0, i % cols - 2); col <= Math.min(cols - 1, i % cols + 2); col++) {
                        near = Math.max(near, size[part[row * cols + col]]);
                    }
                }
                if (near * 50L < most) {
                    solid[i] = 0;
                }
            }
        }
        for (int i = 0; i < solid.length; i++) {
            if (solid[i] >= .5f && size[part[i]] * 50L < most) {
                solid[i] = 0;
            }
        }
    }

    /** A square part of a picture, which may reach beyond it, at the size {@link #SIDE}. Beyond the picture it is black. */
    static float[] square(float[] colours, int rows, int cols, double top, double left, double size) {
        float[] wide = along(colours, 3 * rows, cols, left, size, 1);
        var turned = new float[3 * SIDE * SIDE];
        for (int c = 0; c < 3; c++) {
            float[] channel = Arrays.copyOfRange(wide, c * rows * SIDE, (c + 1) * rows * SIDE);
            System.arraycopy(along(channel, SIDE, rows, top, size, SIDE), 0, turned, c * SIDE * SIDE, SIDE * SIDE);
        }
        return turned;
    }

    /**
     * Lanczos, in one direction.
     *
     * @param lines so many lines of {@code length} pixels each
     * @param apart 1 if the pixels of a line lie side by side, or else how far one is from the next
     */
    private static float[] along(float[] from, int lines, int length, double start, double size, int apart) {
        double scale = size / SIDE;
        double reach = 3 * Math.max(1, scale);
        var to = new float[lines * SIDE];
        IntStream.range(0, SIDE).parallel().forEach(i -> {
            double middle = start + (i + .5) * scale;
            int first = (int) Math.ceil(middle - reach - .5);
            int last = (int) Math.floor(middle + reach - .5);
            var weight = new double[last - first + 1];
            double all = 0;
            for (int j = first; j <= last; j++) {
                double x = (j + .5 - middle) / Math.max(1, scale) * Math.PI;
                all += weight[j - first] = x == 0 ? 1 : 3 * Math.sin(x) * Math.sin(x / 3) / (x * x);
            }
            for (int line = 0; line < lines; line++) {
                double sum = 0;
                for (int j = Math.max(0, first); j <= Math.min(length - 1, last); j++) {
                    sum += weight[j - first] * from[apart == 1 ? line * length + j : j * apart + line];
                }
                to[apart == 1 ? line * SIDE + i : i * SIDE + line] = (float) Math.clamp(sum / all, 0, 1);
            }
        });
        return to;
    }
}

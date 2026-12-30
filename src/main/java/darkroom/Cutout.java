package darkroom;

import java.util.Arrays;
import java.util.stream.IntStream;

/**
 * Cuts a thing out of its picture. {@link Painter} has painted it again before a wall of one strong colour, as in a film studio, so all that has this colour
 * is not the thing, also where a shadow falls on the wall.
 */
final class Cutout {

    /** The colours for the wall. */
    enum Wall {

        GREEN("bright green", 1), BLUE("bright blue", 2), MAGENTA("bright magenta", 0);

        final String name;
        private final int channel;

        Wall(String name, int channel) {
            this.name = name;
            this.channel = channel;
        }

        /** The one that a picture [3, rows, cols] has least of. */
        static Wall least(float[] colours) {
            int pixels = colours.length / 3;
            var much = new double[3];
            for (int i = 0; i < pixels; i++) {
                float r = colours[i];
                float g = colours[pixels + i];
                float b = colours[2 * pixels + i];
                much[0] += Math.max(0, g - Math.max(r, b));
                much[1] += Math.max(0, b - Math.max(r, g));
                much[2] += Math.max(0, Math.min(r, b) - g);
            }
            // green is what painters know best, so it only makes way for a reason
            much[0] = Math.max(0, much[0] - .004 * pixels);
            return much[0] <= much[1] && much[0] <= much[2] ? GREEN : much[1] <= much[2] ? BLUE : MAGENTA;
        }
    }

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

    static String words(Wall wall) {
        return "Show only the main subject of this picture, complete, at the same place and seen from the same side, before a plain, evenly lit, solid " + wall.name
                + " background. Remove everything else, also the ground. No shadow, no text.";
    }

    /**
     * @param colours the thing before the wall, [3, rows, cols] between 0 and 1
     * @return null if there is nothing before the wall, or no wall
     */
    static Thing cut(float[] colours, int rows, int cols) {
        double[] wall = wall(colours, rows, cols);
        double length = Arrays.stream(wall).map(c -> c * c).sum();
        double grey = Arrays.stream(wall).average().orElse(0);
        if (Math.sqrt(length - 3 * grey * grey) < .2) {
            return null;
        }
        var solid = new float[rows * cols];
        IntStream.range(0, solid.length).parallel().forEach(i -> {
            // so much light on the wall comes closest to this colour, and so far away is it still
            double light = 0;
            for (int c = 0; c < 3; c++) {
                light += colours[c * solid.length + i] * wall[c];
            }
            light /= length;
            double far = 0;
            for (int c = 0; c < 3; c++) {
                double d = colours[c * solid.length + i] - light * wall[c];
                far += d * d;
            }
            solid[i] = (float) Math.max(step(Math.sqrt(far), .08, .26), 1 - step(light, .15, .35));
        });
        largest(solid, rows, cols);
        float[] sharp = smaller(solid, rows, cols);
        int top = rows, left = cols, bottom = -1, right = -1;
        for (int i = 0; i < sharp.length; i++) {
            if (sharp[i] > .1f) {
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
        IntStream.range(0, colours.length).parallel().forEach(i -> {
            float share = sharp[i % solid.length];
            // at an edge, the wall shines through, and its light does not belong to the thing
            double through = (1 - solid[i % solid.length]) * wall[i / solid.length];
            alone[i] = share == 0 ? 0 : (float) Math.clamp((colours[i] - through) / Math.max(solid[i % solid.length], .1) * share, 0, 1);
        });
        bare(alone, solid, wall, rows, cols);
        double half = Math.max(right - left, bottom - top) / 2.0 * ROOM;
        return new Thing(square(alone, rows, cols, (top + bottom) / 2.0 - half, (left + right) / 2.0 - half, 2 * half),
                new double[] {(double) left / cols, (double) top / rows, (right + 1.0) / cols, (bottom + 1.0) / rows});
    }

    /** The colour of the wall: the middle one of all colours at the edge of the picture, each channel for itself. */
    private static double[] wall(float[] colours, int rows, int cols) {
        int pixels = rows * cols;
        int edge = Math.max(1, Math.min(rows, cols) / 64);
        int[] outside = IntStream.range(0, pixels).filter(i -> i / cols < edge || i / cols >= rows - edge || i % cols < edge || i % cols >= cols - edge).toArray();
        return IntStream.range(0, 3).mapToDouble(c -> Arrays.stream(outside).mapToDouble(i -> colours[c * pixels + i]).sorted().skip(outside.length / 2).findFirst().orElse(0)).toArray();
    }

    /** Near the wall its light also falls on the thing itself: there, nothing has more of the colour of the wall than of the others. */
    private static void bare(float[] alone, float[] solid, double[] wall, int rows, int cols) {
        double middle = (Arrays.stream(wall).min().orElse(0) + Arrays.stream(wall).max().orElse(0)) / 2;
        int[] strong = IntStream.range(0, 3).filter(c -> wall[c] > middle).toArray();
        int[] weak = IntStream.range(0, 3).filter(c -> wall[c] <= middle).toArray();
        float[] away = away(solid, rows, cols);
        double side = Math.max(rows, cols);
        IntStream.range(0, solid.length).parallel().forEach(i -> {
            float too = Float.MAX_VALUE;
            for (int c : strong) {
                too = Math.min(too, alone[c * solid.length + i]);
            }
            float most = 0;
            for (int c : weak) {
                most = Math.max(most, alone[c * solid.length + i]);
            }
            float less = (float) (Math.max(0, too - most) * (1 - step(away[i], side / 80, side / 32)));
            for (int c : strong) {
                alone[c * solid.length + i] -= less;
            }
        });
    }

    /** How many pixels each one is away from the wall, along rows, columns and diagonals. */
    private static float[] away(float[] solid, int rows, int cols) {
        var away = new float[solid.length];
        for (int i = 0; i < away.length; i++) {
            away[i] = solid[i] < .9f ? 0 : rows + cols;
        }
        for (int way = 1; way >= -1; way -= 2) { // first from above and the left, then from below and the right
            for (int n = 0; n < away.length; n++) {
                int i = way > 0 ? n : away.length - 1 - n;
                int col = i % cols;
                int above = i - way * cols;
                boolean first = way > 0 ? col == 0 : col == cols - 1;
                boolean last = way > 0 ? col == cols - 1 : col == 0;
                if (!first) {
                    away[i] = Math.min(away[i], away[i - way] + 1);
                }
                if (above >= 0 && above < away.length) {
                    away[i] = Math.min(away[i], away[above] + 1);
                    if (!first) {
                        away[i] = Math.min(away[i], away[above - way] + 1.4f);
                    }
                    if (!last) {
                        away[i] = Math.min(away[i], away[above + way] + 1.4f);
                    }
                }
            }
        }
        return away;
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

    /** One pixel less all around, since the edge has seen the wall. */
    private static float[] smaller(float[] solid, int rows, int cols) {
        var least = new float[solid.length];
        IntStream.range(0, solid.length).parallel().forEach(i -> {
            float min = 1;
            for (int row = Math.max(0, i / cols - 1); row <= Math.min(rows - 1, i / cols + 1); row++) {
                for (int col = Math.max(0, i % cols - 1); col <= Math.min(cols - 1, i % cols + 1); col++) {
                    min = Math.min(min, solid[row * cols + col]);
                }
            }
            least[i] = min;
        });
        return least;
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

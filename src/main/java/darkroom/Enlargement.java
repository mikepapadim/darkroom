package darkroom;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;

import ai.beestream.jitnn.JitnnRuntime;

/**
 * Makes a picture two or four times larger, the way the publishers of {@link Enlarger} do: enlarge it plainly, scan it, sharpen the points in one look,
 * develop them, and take the colours from the plain enlargement. Colours are [3, rows, cols] from 0 to 1.
 */
final class Enlargement {

    /** The autoencoder works on tiles of this many pixels at most, which overlap by so many. */
    private static final int TILE = 1120;
    private static final int OVERLAP = 128;
    /** 4096 x 4096 pixels, the most that fits on a GPU with 8 GB. */
    private static final long MOST = 1 << 24;
    /** A point is this many pixels wide. */
    private static final int POINT = 8;
    private static final int COLOURS = 3;
    /** The network takes points of about this size. */
    private static final float SCALE = .3611f;

    /** Hears what is being done, and may throw to stop it. */
    interface Progress {

        void now(String what, double share);
    }

    private final Path network;
    private final Path autoencoder;

    Enlargement(Path network, Path autoencoder) {
        this.network = network;
        this.autoencoder = autoencoder;
    }

    /** Whether a picture of this size is small enough to be made so many times as wide and as high. */
    static boolean fits(int rows, int cols, int times) {
        return (long) rows * cols * times * times <= MOST;
    }

    BufferedImage enlarge(BufferedImage image, int times, Progress progress) throws IOException {
        int rows = image.getHeight();
        int cols = image.getWidth();
        float[] picture = colours(image);
        progress.now("Scanning", 0);
        int high = rows * times;
        int wide = cols * times;
        float[] plain = plain(picture, rows, cols, times);
        int paddedRows = padded(high);
        int paddedCols = padded(wide);
        var enlarger = new Enlarger(network);
        float[] points;
        try {
            enlarger.readAhead();
            points = scan(pad(plain, high, wide, paddedRows, paddedCols), paddedRows, paddedCols);
            progress.now("Sharpening", .2);
            points = enlarger.sharpen(points, paddedRows / POINT, paddedCols / POINT, Enlarger.strength(times));
        } finally {
            enlarger.release();
            JitnnRuntime.reset();
        }
        progress.now("Developing", .4);
        float[] sharp = develop(points, paddedRows, paddedCols, high, wide, progress);
        colour(sharp, plain, high, wide);
        IntStream.range(0, sharp.length).parallel().forEach(i -> sharp[i] = 2 * sharp[i] - 1);
        return Print.image(sharp, new Frame(high / Frame.PATCH, wide / Frame.PATCH));
    }

    static float[] colours(BufferedImage image) {
        int all = image.getWidth() * image.getHeight();
        int[] rgb = image.getRGB(0, 0, image.getWidth(), image.getHeight(), null, 0, image.getWidth());
        var colours = new float[3 * all];
        for (int i = 0; i < colours.length; i++) {
            colours[i] = (rgb[i % all] >> 16 - i / all * 8 & 255) / 255f;
        }
        return colours;
    }

    private float[] scan(float[] picture, int rows, int cols) throws IOException {
        var tiles = tiles(rows, cols);
        var pieces = new float[tiles.size()][];
        for (int i = 0; i < pieces.length; i++) {
            var tile = tiles.get(i);
            pieces[i] = cut(picture, COLOURS, rows, cols, tile);
            for (int j = 0; j < pieces[i].length; j++) {
                pieces[i][j] = 2 * pieces[i][j] - 1;
            }
        }
        float[][] scanned = new Scanner(autoencoder).scan(pieces, tiles.getFirst().rows(), tiles.getFirst().cols());
        var whole = new Mosaic(Enlarger.CHANNELS, rows / POINT, cols / POINT);
        for (int i = 0; i < scanned.length; i++) {
            whole.add(scanned[i], tiles.get(i).points());
        }
        return times(whole.picture(), SCALE);
    }

    private float[] develop(float[] points, int rows, int cols, int high, int wide, Progress progress) throws IOException {
        var tiles = tiles(rows, cols);
        times(points, 1 / SCALE);
        var pieces = new float[tiles.size()][];
        for (int i = 0; i < pieces.length; i++) {
            pieces[i] = cut(points, Enlarger.CHANNELS, rows / POINT, cols / POINT, tiles.get(i).points());
        }
        var whole = new Mosaic(COLOURS, rows, cols);
        var size = tiles.getFirst().points();
        new Developer(autoencoder).developPoints(pieces, size.rows(), size.cols(), (i, developed) -> {
            whole.add(developed, tiles.get(i));
            progress.now("Developing", .4 + .6 * (i + 1) / pieces.length);
        });
        float[] picture = cut(whole.picture(), COLOURS, rows, cols, new Tile(0, 0, high, wide));
        IntStream.range(0, picture.length).parallel().forEach(i -> picture[i] = (picture[i] + 1) / 2);
        return picture;
    }

    private static float[] times(float[] numbers, float by) {
        for (int i = 0; i < numbers.length; i++) {
            numbers[i] *= by;
        }
        return numbers;
    }

    /** The network needs 31 places of 16 pixels at least. */
    private static int padded(int side) {
        return Math.max(Nearby.SEEN, Math.ceilDiv(side, 2 * POINT)) * 2 * POINT;
    }

    private static float[] pad(float[] picture, int rows, int cols, int high, int wide) {
        if (rows == high && cols == wide) {
            return picture;
        }
        var padded = new float[COLOURS * high * wide];
        for (int i = 0; i < padded.length; i++) {
            int row = Math.min(i / wide % high, rows - 1);
            int col = Math.min(i % wide, cols - 1);
            padded[i] = picture[(i / (high * wide) * rows + row) * cols + col];
        }
        return padded;
    }

    /** A rectangle of a picture. */
    record Tile(int top, int left, int rows, int cols) {

        /** The same in points. */
        Tile points() {
            return new Tile(top / POINT, left / POINT, rows / POINT, cols / POINT);
        }
    }

    static List<Tile> tiles(int rows, int cols) {
        int high = tile(rows);
        int wide = tile(cols);
        var tiles = new ArrayList<Tile>();
        for (int top : starts(rows, high)) {
            for (int left : starts(cols, wide)) {
                tiles.add(new Tile(top, left, high, wide));
            }
        }
        return tiles;
    }

    private static int count(int side) {
        return side <= TILE ? 1 : 1 + Math.ceilDiv(side - TILE, TILE - OVERLAP);
    }

    private static int tile(int side) {
        int count = count(side);
        return count == 1 ? side : Math.min(TILE, Math.ceilDiv(side + (count - 1) * OVERLAP, count * 16) * 16);
    }

    private static int[] starts(int side, int tile) {
        int count = count(side);
        return IntStream.range(0, count).map(i -> count == 1 ? 0 : (int) Math.rint((double) i * (side - tile) / (count - 1) / 16) * 16).toArray();
    }

    private static float[] cut(float[] picture, int channels, int rows, int cols, Tile tile) {
        if (tile.rows() == rows && tile.cols() == cols) {
            return picture;
        }
        var piece = new float[channels * tile.rows() * tile.cols()];
        IntStream.range(0, channels * tile.rows()).parallel().forEach(line -> {
            int row = line / tile.rows() * rows + tile.top() + line % tile.rows();
            System.arraycopy(picture, row * cols + tile.left(), piece, line * tile.cols(), tile.cols());
        });
        return piece;
    }

    /** Tiles that fade into each other where they overlap. */
    private static final class Mosaic {

        private final int channels;
        private final int rows;
        private final int cols;
        private final float[] sum;
        private final float[] shares;

        Mosaic(int channels, int rows, int cols) {
            this.channels = channels;
            this.rows = rows;
            this.cols = cols;
            this.sum = new float[channels * rows * cols];
            this.shares = new float[rows * cols];
        }

        void add(float[] piece, Tile tile) {
            float[] down = fade(tile.rows(), tile.top() == 0, tile.top() + tile.rows() == rows);
            float[] right = fade(tile.cols(), tile.left() == 0, tile.left() + tile.cols() == cols);
            IntStream.range(0, tile.rows()).parallel().forEach(row -> {
                int to = (tile.top() + row) * cols + tile.left();
                for (int channel = 0; channel < channels; channel++) {
                    int from = (channel * tile.rows() + row) * tile.cols();
                    int at = channel * rows * cols + to;
                    for (int col = 0; col < right.length; col++) {
                        sum[at + col] += piece[from + col] * down[row] * right[col];
                    }
                }
                for (int col = 0; col < right.length; col++) {
                    shares[to + col] += down[row] * right[col];
                }
            });
        }

        float[] picture() {
            IntStream.range(0, channels * rows).parallel().forEach(line -> {
                for (int col = 0; col < cols; col++) {
                    sum[line * cols + col] /= Math.max(shares[line % rows * cols + col], 1e-8f);
                }
            });
            return sum;
        }

        /** Rises and falls like a wave, but not at the edge of the picture. */
        private static float[] fade(int length, boolean first, boolean last) {
            var fade = new float[length];
            for (int i = 0; i < length; i++) {
                boolean edge = i < length / 2 ? first : last;
                fade[i] = edge ? 1 : (float) (.5 - .5 * Math.cos(2 * Math.PI * i / length));
            }
            return fade;
        }
    }

    /** The plain enlargement, with a curve through the four nearest pixels in each direction. */
    static float[] plain(float[] picture, int rows, int cols, int times) {
        int wide = cols * times;
        int high = rows * times;
        var lines = new float[COLOURS * rows * wide];
        var across = new Curve(cols, times);
        IntStream.range(0, COLOURS * rows).parallel().forEach(line -> {
            for (int col = 0; col < wide; col++) {
                float v = 0;
                for (int i = 0; i < 4; i++) {
                    v += picture[line * cols + across.from[4 * col + i]] * across.share[4 * col + i];
                }
                lines[line * wide + col] = v;
            }
        });
        var enlarged = new float[COLOURS * high * wide];
        var down = new Curve(rows, times);
        IntStream.range(0, COLOURS * high).parallel().forEach(line -> {
            int row = line % high;
            int first = line / high * rows;
            for (int i = 0; i < 4; i++) {
                int from = (first + down.from[4 * row + i]) * wide;
                float share = down.share[4 * row + i];
                for (int col = 0; col < wide; col++) {
                    enlarged[line * wide + col] += lines[from + col] * share;
                }
            }
            for (int col = 0; col < wide; col++) {
                enlarged[line * wide + col] = Math.clamp(enlarged[line * wide + col], 0f, 1f);
            }
        });
        return enlarged;
    }

    /** Which four pixels each new one is made of, and how much of each. */
    private static final class Curve {

        private final int[] from;
        private final float[] share;

        Curve(int side, int times) {
            from = new int[4 * side * times];
            share = new float[from.length];
            for (int i = 0; i < from.length; i++) {
                double at = (i / 4 + .5) / times - .5;
                int pixel = (int) Math.floor(at) - 1 + i % 4;
                double away = Math.abs(at - pixel);
                from[i] = Math.clamp(pixel, 0, side - 1);
                share[i] = (float) (away <= 1 ? (1.25 * away - 2.25) * away * away + 1 : ((-.75 * away + 3.75) * away - 6) * away + 3);
            }
        }
    }

    /** Gives a picture the rough colours of another, and leaves its details: what is added is their difference, blurred five times, each wider. */
    static void colour(float[] picture, float[] like, int rows, int cols) {
        IntStream.range(0, COLOURS).forEach(c -> {
            int first = c * rows * cols;
            var difference = new float[rows * cols];
            var between = new float[rows * cols];
            IntStream.range(0, rows).parallel().forEach(row -> {
                for (int i = row * cols; i < (row + 1) * cols; i++) {
                    difference[i] = like[first + i] - picture[first + i];
                }
            });
            for (int reach = 1; reach <= 16; reach *= 2) {
                int r = reach;
                IntStream.range(0, rows).parallel().forEach(row -> {
                    int above = Math.max(row - r, 0) * cols;
                    int below = Math.min(row + r, rows - 1) * cols;
                    for (int col = 0; col < cols; col++) {
                        between[row * cols + col] = .25f * (difference[above + col] + difference[below + col]) + .5f * difference[row * cols + col];
                    }
                });
                IntStream.range(0, rows).parallel().forEach(row -> {
                    int line = row * cols;
                    for (int col = 0; col < cols; col++) {
                        difference[line + col] = .25f * (between[line + Math.max(col - r, 0)] + between[line + Math.min(col + r, cols - 1)]) + .5f * between[line + col];
                    }
                });
            }
            IntStream.range(0, rows).parallel().forEach(row -> {
                for (int i = row * cols; i < (row + 1) * cols; i++) {
                    picture[first + i] = Math.clamp(picture[first + i] + difference[i], 0f, 1f);
                }
            });
        });
    }
}

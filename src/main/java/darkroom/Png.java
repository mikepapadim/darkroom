package darkroom;

import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.stream.IntStream;
import java.util.zip.Adler32;
import java.util.zip.CRC32;
import java.util.zip.Deflater;

/** Writes a PNG with all cores: ImageIO compresses on one, which takes seconds for 16 million pixels. The strips are compressed apart and make one stream together. */
final class Png {

    private static final byte[] SIGNATURE = {(byte) 0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    private static final int COLOURS = 3;
    private static final int STRIP = 64; // rows
    private static final int SUB = 1;
    private static final int UP = 2;
    private static final int PAETH = 4;

    private Png() {
    }

    /** Rows with the number of their filter in front, and the same compressed. */
    private record Strip(byte[] plain, byte[] packed) {
    }

    /** @param texts what the picture says about itself: keywords and texts */
    static void write(BufferedImage image, Map<String, String> texts, Path file) throws IOException {
        int width = image.getWidth();
        int height = image.getHeight();
        int[] pixels = image.getRGB(0, 0, width, height, null, 0, width);
        int count = Math.ceilDiv(height, STRIP);
        var strips = IntStream.range(0, count).parallel().mapToObj(i -> strip(pixels, width, i * STRIP, Math.min(height, (i + 1) * STRIP), i == count - 1)).toList();
        try (var out = new DataOutputStream(new java.io.BufferedOutputStream(Files.newOutputStream(file), 1 << 16))) {
            out.write(SIGNATURE);
            chunk(out, "IHDR", java.nio.ByteBuffer.allocate(13).putInt(width).putInt(height).put(new byte[] {8, 2, 0, 0, 0}).array());
            for (var text : texts.entrySet()) {
                chunk(out, "iTXt", (text.getKey() + "\0\0\0\0\0" + text.getValue()).getBytes(StandardCharsets.UTF_8)); // not compressed, no language
            }
            var sum = new Adler32();
            chunk(out, "IDAT", new byte[] {0x78, (byte) 0x9c}); // the beginning of a zlib stream
            for (Strip strip : strips) {
                sum.update(strip.plain());
                chunk(out, "IDAT", strip.packed());
            }
            chunk(out, "IDAT", java.nio.ByteBuffer.allocate(4).putInt((int) sum.getValue()).array());
            chunk(out, "IEND", new byte[0]);
        }
    }

    private static void chunk(DataOutputStream out, String type, byte[] data) throws IOException {
        byte[] name = type.getBytes(StandardCharsets.US_ASCII);
        var sum = new CRC32();
        sum.update(name);
        sum.update(data);
        out.writeInt(data.length);
        out.write(name);
        out.write(data);
        out.writeInt((int) sum.getValue());
    }

    private static Strip strip(int[] pixels, int width, int from, int to, boolean last) {
        int length = width * COLOURS;
        var plain = new byte[(to - from) * (1 + length)];
        var above = new byte[length];
        var row = new byte[length];
        if (from > 0) {
            bytes(pixels, (from - 1) * width, above);
        }
        for (int y = from; y < to; y++) {
            bytes(pixels, y * width, row);
            int filter = PAETH;
            long least = Long.MAX_VALUE;
            for (int candidate : new int[] {SUB, UP, PAETH}) {
                long size = 0;
                for (int i = 0; i < length; i++) {
                    size += Math.abs(filtered(candidate, row, above, i));
                }
                if (size < least) {
                    least = size;
                    filter = candidate;
                }
            }
            int at = (y - from) * (1 + length);
            plain[at] = (byte) filter;
            for (int i = 0; i < length; i++) {
                plain[at + 1 + i] = filtered(filter, row, above, i);
            }
            var other = above;
            above = row;
            row = other;
        }
        return new Strip(plain, packed(plain, last));
    }

    private static void bytes(int[] pixels, int from, byte[] row) {
        for (int i = 0; i < row.length; i += COLOURS) {
            int pixel = pixels[from + i / COLOURS];
            row[i] = (byte) (pixel >> 16);
            row[i + 1] = (byte) (pixel >> 8);
            row[i + 2] = (byte) pixel;
        }
    }

    /** The difference between a byte and what its neighbours let expect. */
    private static byte filtered(int filter, byte[] row, byte[] above, int i) {
        int left = i < COLOURS ? 0 : row[i - COLOURS] & 255;
        int up = above[i] & 255;
        int expected = left;
        if (filter == UP) {
            expected = up;
        } else if (filter == PAETH) {
            int corner = i < COLOURS ? 0 : above[i - COLOURS] & 255;
            int toLeft = Math.abs(up - corner);
            int toUp = Math.abs(left - corner);
            int toCorner = Math.abs(left + up - 2 * corner);
            expected = toLeft <= toUp && toLeft <= toCorner ? left : toUp <= toCorner ? up : corner;
        }
        return (byte) (row[i] - expected);
    }

    private static byte[] packed(byte[] plain, boolean last) {
        try (var deflater = new Closing()) {
            deflater.setInput(plain);
            if (last) {
                deflater.finish();
            }
            var out = new ByteArrayOutputStream(plain.length / 2);
            var buffer = new byte[1 << 16];
            int n;
            do {
                n = deflater.deflate(buffer, 0, buffer.length, last ? Deflater.NO_FLUSH : Deflater.SYNC_FLUSH); // a flush ends at a whole byte
                out.write(buffer, 0, n);
            } while (n == buffer.length || last && !deflater.finished());
            return out.toByteArray();
        }
    }

    /** Without the frame of zlib, which the whole stream has only once. */
    private static final class Closing extends Deflater implements AutoCloseable {

        Closing() {
            super(Deflater.DEFAULT_COMPRESSION, true);
        }

        @Override
        public void close() {
            end();
        }
    }
}

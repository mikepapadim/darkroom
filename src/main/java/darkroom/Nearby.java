package darkroom;

import ai.beestream.jitnn.engine.Emitter;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.enums.MMAShape;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * Attention in which each place of a picture sees only the 31 x 31 places around it, or the nearest 31 at an edge. It runs on the tensor cores of an NVIDIA
 * GPU, and makes no copy of what the places see.
 * <p>
 * 128 threads work for 8 x 8 neighbouring places and one head. Together these see at most 38 x 38 places, which pass by 32 at a time. The way the numbers lie
 * in the shared memory, and how the largest score so far is kept, follow FlashMma of jitNN, Copyright 2026 Beestream Ltd., Apache License 2.0.
 */
final class Nearby {

    /** How many rows and columns a place sees. */
    static final int SEEN = 31;
    private static final int BLOCK = 8;
    private static final int AROUND = BLOCK + SEEN - 1;
    /** Numbers of an attention head. */
    static final int HEAD = 128;
    private static final int THREADS = 128;
    private static final float NEVER = -3.0e38f;

    private Nearby() {
    }

    /** @param wide questions, keys and values of each place, one after the other, and of each its heads */
    static void see(Emitter e, HalfFloatArray wide, HalfFloatArray y, int heads, int rows, int cols) {
        if (e.isMetal()) {
            MetalNearby.see(e, wide, y, heads, rows, cols);
            return;
        }
        int groups = heads * Math.ceilDiv(rows, BLOCK) * Math.ceilDiv(cols, BLOCK);
        e.task(Emitter.blocks1D(groups, THREADS), (g, id) -> g.task(id, Nearby::see, e.context(), wide, y, heads, rows, cols));
    }

    static void see(KernelContext kc, HalfFloatArray table, HalfFloatArray y, int heads, int rows, int cols) {
        int[] asking = kc.allocateIntLocalArray(4096);
        int[] asked = kc.allocateIntLocalArray(2048);
        int[] told = kc.allocateIntLocalArray(2048);
        int[] shares = kc.allocateIntLocalArray(1024);
        float[] row = kc.allocateFloatLocalArray(256);
        int thread = kc.localIdx;
        int lane = thread % 32;
        int warp = thread / 32;
        int four = lane % 4;
        int above = lane / 4; // each thread holds numbers of two places: this one, and the one 8 further down

        int down = (rows + BLOCK - 1) / BLOCK;
        int across = (cols + BLOCK - 1) / BLOCK;
        int head = kc.groupIdx / (down * across);
        int block = kc.groupIdx % (down * across);
        int top = block / across * BLOCK;
        int left = block % across * BLOCK;
        int high = TornadoMath.min(AROUND, rows);
        int wide = TornadoMath.min(AROUND, cols);
        int firstRow = from(top, high, rows);
        int firstCol = from(left, wide, cols);
        int width = 3 * heads * HEAD;

        // questions: 4 x 8 pieces of 16 places x 16 numbers, two numbers together
        for (int i = thread; i < 4096; i += THREADS) {
            int piece = i / 128;
            int place = piece / 8 * 16 + i / 8 % 16;
            int r = top + place / BLOCK;
            int c = left + place % BLOCK;
            int at = (r * cols + c) * width + head * HEAD + piece % 8 * 16 + i % 8 * 2;
            asking[i] = two(table, at, at + 1, r < rows && c < cols, r < rows && c < cols);
        }
        kc.localBarrier();
        HalfFloat[] q0 = kc.mmaLoadA(asking, 16, (warp * 8) * 512);
        HalfFloat[] q1 = kc.mmaLoadA(asking, 16, (warp * 8 + 1) * 512);
        HalfFloat[] q2 = kc.mmaLoadA(asking, 16, (warp * 8 + 2) * 512);
        HalfFloat[] q3 = kc.mmaLoadA(asking, 16, (warp * 8 + 3) * 512);
        HalfFloat[] q4 = kc.mmaLoadA(asking, 16, (warp * 8 + 4) * 512);
        HalfFloat[] q5 = kc.mmaLoadA(asking, 16, (warp * 8 + 5) * 512);
        HalfFloat[] q6 = kc.mmaLoadA(asking, 16, (warp * 8 + 6) * 512);
        HalfFloat[] q7 = kc.mmaLoadA(asking, 16, (warp * 8 + 7) * 512);

        // where the two places of this thread begin to see
        int mine = warp * 16 + above;
        int rowA = from(top + mine / BLOCK, SEEN, rows) - firstRow;
        int colA = from(left + mine % BLOCK, SEEN, cols) - firstCol;
        int rowB = from(top + mine / BLOCK + 1, SEEN, rows) - firstRow;
        float[] score = new float[16];
        float[] sum = new float[64];
        for (int i = 0; i < 64; i++) {
            sum[i] = 0;
        }
        float mostA = NEVER;
        float mostB = NEVER;
        float allA = 0;
        float allB = 0;

        for (int first = 0; first < high * wide; first += 32) {
            // keys: 8 x 4 pieces of 16 numbers x 8 places; values: 2 x 16 pieces of 16 places x 8 numbers
            for (int i = thread; i < 2048; i += THREADS) {
                int piece = i / 64;
                int deep = i / 4 % 16;
                int one = first + piece % 4 * 8 + i % 4 * 2;
                int number = (heads + head) * HEAD + piece / 4 * 16 + deep;
                asked[i] = two(table, at(one, wide, firstRow, firstCol, cols) * width + number, at(one + 1, wide, firstRow, firstCol, cols) * width + number, one < high * wide, one + 1 < high * wide);
                int place = first + piece / 16 * 16 + deep;
                int from = at(place, wide, firstRow, firstCol, cols) * width + (2 * heads + head) * HEAD + piece % 16 * 8 + i % 4 * 2;
                told[i] = two(table, from, from + 1, place < high * wide, place < high * wide);
            }
            kc.localBarrier();
            float newA = NEVER;
            float newB = NEVER;
            for (int n = 0; n < 4; n++) {
                float[] s = kc.mmaFragment(0.0f);
                s = kc.mma(q0, kc.mmaLoadB(asked, 16, n * 256), s, MMAShape.M16N8K16);
                s = kc.mma(q1, kc.mmaLoadB(asked, 16, (4 + n) * 256), s, MMAShape.M16N8K16);
                s = kc.mma(q2, kc.mmaLoadB(asked, 16, (8 + n) * 256), s, MMAShape.M16N8K16);
                s = kc.mma(q3, kc.mmaLoadB(asked, 16, (12 + n) * 256), s, MMAShape.M16N8K16);
                s = kc.mma(q4, kc.mmaLoadB(asked, 16, (16 + n) * 256), s, MMAShape.M16N8K16);
                s = kc.mma(q5, kc.mmaLoadB(asked, 16, (20 + n) * 256), s, MMAShape.M16N8K16);
                s = kc.mma(q6, kc.mmaLoadB(asked, 16, (24 + n) * 256), s, MMAShape.M16N8K16);
                s = kc.mma(q7, kc.mmaLoadB(asked, 16, (28 + n) * 256), s, MMAShape.M16N8K16);
                int one = first + n * 8 + four * 2;
                score[4 * n] = score(s[0], one, high, wide, rowA, colA);
                score[4 * n + 1] = score(s[1], one + 1, high, wide, rowA, colA);
                score[4 * n + 2] = score(s[2], one, high, wide, rowB, colA);
                score[4 * n + 3] = score(s[3], one + 1, high, wide, rowB, colA);
                newA = TornadoMath.max(newA, TornadoMath.max(score[4 * n], score[4 * n + 1]));
                newB = TornadoMath.max(newB, TornadoMath.max(score[4 * n + 2], score[4 * n + 3]));
            }
            row[mine * 4 + four] = newA;
            row[(mine + 8) * 4 + four] = newB;
            kc.localBarrier();
            newA = TornadoMath.max(mostA, most(row, mine * 4));
            newB = TornadoMath.max(mostB, most(row, (mine + 8) * 4));
            float lessA = TornadoMath.exp(mostA - newA);
            float lessB = TornadoMath.exp(mostB - newB);
            mostA = newA;
            mostB = newB;
            allA *= lessA;
            allB *= lessB;
            for (int n = 0; n < 4; n++) {
                float a = share(score[4 * n], mostA);
                float b = share(score[4 * n + 1], mostA);
                float c = share(score[4 * n + 2], mostB);
                float d = share(score[4 * n + 3], mostB);
                allA += a + b;
                allB += c + d;
                int to = (warp * 2 + n / 2) * 128 + above * 8 + n % 2 * 4 + four;
                shares[to] = two(a, b);
                shares[to + 64] = two(c, d);
            }
            kc.localBarrier();
            HalfFloat[] p0 = kc.mmaLoadA(shares, 16, warp * 2 * 512);
            HalfFloat[] p1 = kc.mmaLoadA(shares, 16, (warp * 2 + 1) * 512);
            for (int n = 0; n < 16; n++) {
                float[] s = kc.mmaFragment(0.0f);
                s = kc.mma(p0, kc.mmaLoadB(told, 16, n * 256), s, MMAShape.M16N8K16);
                s = kc.mma(p1, kc.mmaLoadB(told, 16, (16 + n) * 256), s, MMAShape.M16N8K16);
                sum[4 * n] = sum[4 * n] * lessA + s[0];
                sum[4 * n + 1] = sum[4 * n + 1] * lessA + s[1];
                sum[4 * n + 2] = sum[4 * n + 2] * lessB + s[2];
                sum[4 * n + 3] = sum[4 * n + 3] * lessB + s[3];
            }
            kc.localBarrier();
        }
        row[mine * 4 + four] = allA;
        row[(mine + 8) * 4 + four] = allB;
        kc.localBarrier();
        allA = row[mine * 4] + row[mine * 4 + 1] + row[mine * 4 + 2] + row[mine * 4 + 3];
        allB = row[mine * 4 + 32] + row[mine * 4 + 33] + row[mine * 4 + 34] + row[mine * 4 + 35];
        int r = top + mine / BLOCK;
        int c = left + mine % BLOCK;
        int to = ((r * cols + c) * heads + head) * HEAD + four * 2;
        int next = cols * heads * HEAD;
        for (int n = 0; n < 16; n++) {
            if (r < rows && c < cols) {
                y.set(to + n * 8, new HalfFloat(sum[4 * n] / allA));
                y.set(to + n * 8 + 1, new HalfFloat(sum[4 * n + 1] / allA));
            }
            if (r + 1 < rows && c < cols) {
                y.set(to + next + n * 8, new HalfFloat(sum[4 * n + 2] / allB));
                y.set(to + next + n * 8 + 1, new HalfFloat(sum[4 * n + 3] / allB));
            }
        }
    }

    /** The first row or column that a place sees, if it sees so many. For a block: what its first place sees. */
    static int from(int place, int seen, int side) {
        return TornadoMath.min(TornadoMath.max(place - SEEN / 2, 0), side - seen);
    }

    /** The place in the picture of one that a block sees. */
    static int at(int seen, int wide, int firstRow, int firstCol, int cols) {
        return (firstRow + seen / wide) * cols + firstCol + seen % wide;
    }

    private static float score(float product, int seen, int high, int wide, int row, int col) {
        int down = seen / wide - row;
        int right = seen % wide - col;
        float score = NEVER;
        if (seen < high * wide && down >= 0 && down < SEEN && right >= 0 && right < SEEN) {
            score = product * 0.088388347648f; // one over the root of 128
        }
        return score;
    }

    private static float share(float score, float most) {
        float share = 0;
        if (score > -1.0e38f) {
            share = TornadoMath.exp(score - most);
        }
        return share;
    }

    private static float most(float[] of, int at) {
        return TornadoMath.max(TornadoMath.max(of[at], of[at + 1]), TornadoMath.max(of[at + 2], of[at + 3]));
    }

    /** Two numbers of 16 bits side by side, or zeros. */
    private static int two(HalfFloatArray x, int first, int second, boolean one, boolean other) {
        int both = 0;
        if (one) {
            both = x.get(first).getHalfFloatValue() & 0xFFFF;
        }
        if (other) {
            both |= (x.get(second).getHalfFloatValue() & 0xFFFF) << 16;
        }
        return both;
    }

    private static int two(float first, float second) {
        return new HalfFloat(first).getHalfFloatValue() & 0xFFFF | (new HalfFloat(second).getHalfFloatValue() & 0xFFFF) << 16;
    }
}

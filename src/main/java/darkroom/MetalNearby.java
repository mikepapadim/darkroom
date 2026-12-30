package darkroom;

import ai.beestream.jitnn.engine.Emitter;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.matrix.Matrix8x8Float;
import uk.ac.manchester.tornado.api.types.matrix.Matrix8x8Half;

/**
 * The attention of {@link Nearby} for Apple silicon, with the matrix instructions of {@link Metal}. 8 x 8 places work together, a row of them in each simdgroup.
 * They share what any of them sees, up to 38 x 38 places, and each leaves out what is too far from it.
 */
final class MetalNearby {

    private static final int BLOCK = 8;
    private static final int AROUND = BLOCK + Nearby.SEEN - 1;
    private static final int LOOKING = 256;
    private static final float SCALE = 0.088388347648f; // 1 / sqrt(128)

    private MetalNearby() {
    }

    static void see(Emitter e, HalfFloatArray wide, HalfFloatArray y, int heads, int rows, int cols) {
        int groups = heads * Emitter.ceilDiv(rows, BLOCK) * Emitter.ceilDiv(cols, BLOCK);
        e.task(Emitter.blocks1D(groups, LOOKING), (g, id) -> g.task(id, MetalNearby::see, e.context(), wide, y, heads, rows, cols));
    }

    private static Matrix8x8Float add(KernelContext kc, Matrix8x8Half a, Matrix8x8Half b, Matrix8x8Float sum) {
        return kc.simdgroupMatrixMultiplyAccumulate(a, b, sum);
    }

    private static Matrix8x8Float add(KernelContext kc, Matrix8x8Float a, Matrix8x8Half b, Matrix8x8Float sum) {
        return kc.simdgroupMatrixMultiplyAccumulate(a, b, sum);
    }

    /** Nothing for what is too far to the left or right. */
    private static float share(boolean inRow, int right, float product) {
        return inRow & right >= 0 & right < Nearby.SEEN ? TornadoMath.exp(product * SCALE) : 0.0f;
    }

    /**
     * As in {@link Metal#attention}, nobody looks for the largest score first: the scales in this network keep every score between -67 and 67. The last places of a row
     * move back to fit, and are then done twice.
     */
    static void see(KernelContext kc, HalfFloatArray table, HalfFloatArray y, int heads, int rows, int cols) {
        HalfFloat[] keys = kc.allocateHalfFloatLocalArray(32 * 128);
        HalfFloat[] values = kc.allocateHalfFloatLocalArray(32 * 128);
        float[] shares = kc.allocateFloatLocalArray(64 * 32);
        int thread = kc.localIdx;
        int lane = thread % 32;
        int mine = thread / 32 * 8 * 32;
        int down = (rows + BLOCK - 1) / BLOCK;
        int across = (cols + BLOCK - 1) / BLOCK;
        int head = kc.groupIdx / (down * across);
        int block = kc.groupIdx % (down * across);
        int top = block / across * BLOCK;
        int left = TornadoMath.min(block % across * BLOCK, cols - BLOCK);
        int high = TornadoMath.min(AROUND, rows);
        int wide = TornadoMath.min(AROUND, cols);
        int seen = high * wide;
        int firstRow = Nearby.from(top, high, rows);
        int firstCol = Nearby.from(left, wide, cols);
        int width = 3 * heads * Nearby.HEAD;
        int row = TornadoMath.min(top + thread / 32, rows - 1);
        int at = (row * cols + left) * width + head * Nearby.HEAD;
        // where the places of this simdgroup begin to see, in rows and columns of what the block sees
        int fromRow = Nearby.from(row, Nearby.SEEN, rows) - firstRow;
        int from0 = Nearby.from(left, Nearby.SEEN, cols) - firstCol;
        int from1 = Nearby.from(left + 1, Nearby.SEEN, cols) - firstCol;
        int from2 = Nearby.from(left + 2, Nearby.SEEN, cols) - firstCol;
        int from3 = Nearby.from(left + 3, Nearby.SEEN, cols) - firstCol;
        int from4 = Nearby.from(left + 4, Nearby.SEEN, cols) - firstCol;
        int from5 = Nearby.from(left + 5, Nearby.SEEN, cols) - firstCol;
        int from6 = Nearby.from(left + 6, Nearby.SEEN, cols) - firstCol;
        int from7 = Nearby.from(left + 7, Nearby.SEEN, cols) - firstCol;
        // what this thread has seen of the total of each row
        float t0 = 0.0f; float t1 = 0.0f; float t2 = 0.0f; float t3 = 0.0f;
        float t4 = 0.0f; float t5 = 0.0f; float t6 = 0.0f; float t7 = 0.0f;
        Matrix8x8Half q0 = kc.simdgroupMatrixLoad(table, at + 0, width); Matrix8x8Half q1 = kc.simdgroupMatrixLoad(table, at + 8, width);
        Matrix8x8Half q2 = kc.simdgroupMatrixLoad(table, at + 16, width); Matrix8x8Half q3 = kc.simdgroupMatrixLoad(table, at + 24, width);
        Matrix8x8Half q4 = kc.simdgroupMatrixLoad(table, at + 32, width); Matrix8x8Half q5 = kc.simdgroupMatrixLoad(table, at + 40, width);
        Matrix8x8Half q6 = kc.simdgroupMatrixLoad(table, at + 48, width); Matrix8x8Half q7 = kc.simdgroupMatrixLoad(table, at + 56, width);
        Matrix8x8Half q8 = kc.simdgroupMatrixLoad(table, at + 64, width); Matrix8x8Half q9 = kc.simdgroupMatrixLoad(table, at + 72, width);
        Matrix8x8Half q10 = kc.simdgroupMatrixLoad(table, at + 80, width); Matrix8x8Half q11 = kc.simdgroupMatrixLoad(table, at + 88, width);
        Matrix8x8Half q12 = kc.simdgroupMatrixLoad(table, at + 96, width); Matrix8x8Half q13 = kc.simdgroupMatrixLoad(table, at + 104, width);
        Matrix8x8Half q14 = kc.simdgroupMatrixLoad(table, at + 112, width); Matrix8x8Half q15 = kc.simdgroupMatrixLoad(table, at + 120, width);
        Matrix8x8Float o0 = kc.simdgroupMatrixZero(); Matrix8x8Float o1 = kc.simdgroupMatrixZero();
        Matrix8x8Float o2 = kc.simdgroupMatrixZero(); Matrix8x8Float o3 = kc.simdgroupMatrixZero();
        Matrix8x8Float o4 = kc.simdgroupMatrixZero(); Matrix8x8Float o5 = kc.simdgroupMatrixZero();
        Matrix8x8Float o6 = kc.simdgroupMatrixZero(); Matrix8x8Float o7 = kc.simdgroupMatrixZero();
        Matrix8x8Float o8 = kc.simdgroupMatrixZero(); Matrix8x8Float o9 = kc.simdgroupMatrixZero();
        Matrix8x8Float o10 = kc.simdgroupMatrixZero(); Matrix8x8Float o11 = kc.simdgroupMatrixZero();
        Matrix8x8Float o12 = kc.simdgroupMatrixZero(); Matrix8x8Float o13 = kc.simdgroupMatrixZero();
        Matrix8x8Float o14 = kc.simdgroupMatrixZero(); Matrix8x8Float o15 = kc.simdgroupMatrixZero();
        for (int key = 0; key < seen; key += 32) {
            for (int j = thread * 8; j < 32 * 128; j += LOOKING * 8) {
                int there = Nearby.at(TornadoMath.min(key + j / 128, seen - 1), wide, firstRow, firstCol, cols) * width + (heads + head) * Nearby.HEAD + j % 128;
                for (int i = 0; i < 8; i++) {
                    keys[j + i] = table.get(there + i);
                }
            }
            for (int j = thread * 8; j < 32 * 128; j += LOOKING * 8) {
                int there = Nearby.at(TornadoMath.min(key + j / 128, seen - 1), wide, firstRow, firstCol, cols) * width + (2 * heads + head) * Nearby.HEAD + j % 128;
                for (int i = 0; i < 8; i++) {
                    values[j + i] = table.get(there + i);
                }
            }
            kc.localBarrier();
            Matrix8x8Float s0 = kc.simdgroupMatrixZero(); Matrix8x8Float s1 = kc.simdgroupMatrixZero();
            Matrix8x8Float s2 = kc.simdgroupMatrixZero(); Matrix8x8Float s3 = kc.simdgroupMatrixZero();
            s0 = add(kc, q0, kc.simdgroupMatrixLoadTransposed(keys, 0, 128), s0); s1 = add(kc, q0, kc.simdgroupMatrixLoadTransposed(keys, 1024, 128), s1);
            s2 = add(kc, q0, kc.simdgroupMatrixLoadTransposed(keys, 2048, 128), s2); s3 = add(kc, q0, kc.simdgroupMatrixLoadTransposed(keys, 3072, 128), s3);
            s0 = add(kc, q1, kc.simdgroupMatrixLoadTransposed(keys, 8, 128), s0); s1 = add(kc, q1, kc.simdgroupMatrixLoadTransposed(keys, 1032, 128), s1);
            s2 = add(kc, q1, kc.simdgroupMatrixLoadTransposed(keys, 2056, 128), s2); s3 = add(kc, q1, kc.simdgroupMatrixLoadTransposed(keys, 3080, 128), s3);
            s0 = add(kc, q2, kc.simdgroupMatrixLoadTransposed(keys, 16, 128), s0); s1 = add(kc, q2, kc.simdgroupMatrixLoadTransposed(keys, 1040, 128), s1);
            s2 = add(kc, q2, kc.simdgroupMatrixLoadTransposed(keys, 2064, 128), s2); s3 = add(kc, q2, kc.simdgroupMatrixLoadTransposed(keys, 3088, 128), s3);
            s0 = add(kc, q3, kc.simdgroupMatrixLoadTransposed(keys, 24, 128), s0); s1 = add(kc, q3, kc.simdgroupMatrixLoadTransposed(keys, 1048, 128), s1);
            s2 = add(kc, q3, kc.simdgroupMatrixLoadTransposed(keys, 2072, 128), s2); s3 = add(kc, q3, kc.simdgroupMatrixLoadTransposed(keys, 3096, 128), s3);
            s0 = add(kc, q4, kc.simdgroupMatrixLoadTransposed(keys, 32, 128), s0); s1 = add(kc, q4, kc.simdgroupMatrixLoadTransposed(keys, 1056, 128), s1);
            s2 = add(kc, q4, kc.simdgroupMatrixLoadTransposed(keys, 2080, 128), s2); s3 = add(kc, q4, kc.simdgroupMatrixLoadTransposed(keys, 3104, 128), s3);
            s0 = add(kc, q5, kc.simdgroupMatrixLoadTransposed(keys, 40, 128), s0); s1 = add(kc, q5, kc.simdgroupMatrixLoadTransposed(keys, 1064, 128), s1);
            s2 = add(kc, q5, kc.simdgroupMatrixLoadTransposed(keys, 2088, 128), s2); s3 = add(kc, q5, kc.simdgroupMatrixLoadTransposed(keys, 3112, 128), s3);
            s0 = add(kc, q6, kc.simdgroupMatrixLoadTransposed(keys, 48, 128), s0); s1 = add(kc, q6, kc.simdgroupMatrixLoadTransposed(keys, 1072, 128), s1);
            s2 = add(kc, q6, kc.simdgroupMatrixLoadTransposed(keys, 2096, 128), s2); s3 = add(kc, q6, kc.simdgroupMatrixLoadTransposed(keys, 3120, 128), s3);
            s0 = add(kc, q7, kc.simdgroupMatrixLoadTransposed(keys, 56, 128), s0); s1 = add(kc, q7, kc.simdgroupMatrixLoadTransposed(keys, 1080, 128), s1);
            s2 = add(kc, q7, kc.simdgroupMatrixLoadTransposed(keys, 2104, 128), s2); s3 = add(kc, q7, kc.simdgroupMatrixLoadTransposed(keys, 3128, 128), s3);
            s0 = add(kc, q8, kc.simdgroupMatrixLoadTransposed(keys, 64, 128), s0); s1 = add(kc, q8, kc.simdgroupMatrixLoadTransposed(keys, 1088, 128), s1);
            s2 = add(kc, q8, kc.simdgroupMatrixLoadTransposed(keys, 2112, 128), s2); s3 = add(kc, q8, kc.simdgroupMatrixLoadTransposed(keys, 3136, 128), s3);
            s0 = add(kc, q9, kc.simdgroupMatrixLoadTransposed(keys, 72, 128), s0); s1 = add(kc, q9, kc.simdgroupMatrixLoadTransposed(keys, 1096, 128), s1);
            s2 = add(kc, q9, kc.simdgroupMatrixLoadTransposed(keys, 2120, 128), s2); s3 = add(kc, q9, kc.simdgroupMatrixLoadTransposed(keys, 3144, 128), s3);
            s0 = add(kc, q10, kc.simdgroupMatrixLoadTransposed(keys, 80, 128), s0); s1 = add(kc, q10, kc.simdgroupMatrixLoadTransposed(keys, 1104, 128), s1);
            s2 = add(kc, q10, kc.simdgroupMatrixLoadTransposed(keys, 2128, 128), s2); s3 = add(kc, q10, kc.simdgroupMatrixLoadTransposed(keys, 3152, 128), s3);
            s0 = add(kc, q11, kc.simdgroupMatrixLoadTransposed(keys, 88, 128), s0); s1 = add(kc, q11, kc.simdgroupMatrixLoadTransposed(keys, 1112, 128), s1);
            s2 = add(kc, q11, kc.simdgroupMatrixLoadTransposed(keys, 2136, 128), s2); s3 = add(kc, q11, kc.simdgroupMatrixLoadTransposed(keys, 3160, 128), s3);
            s0 = add(kc, q12, kc.simdgroupMatrixLoadTransposed(keys, 96, 128), s0); s1 = add(kc, q12, kc.simdgroupMatrixLoadTransposed(keys, 1120, 128), s1);
            s2 = add(kc, q12, kc.simdgroupMatrixLoadTransposed(keys, 2144, 128), s2); s3 = add(kc, q12, kc.simdgroupMatrixLoadTransposed(keys, 3168, 128), s3);
            s0 = add(kc, q13, kc.simdgroupMatrixLoadTransposed(keys, 104, 128), s0); s1 = add(kc, q13, kc.simdgroupMatrixLoadTransposed(keys, 1128, 128), s1);
            s2 = add(kc, q13, kc.simdgroupMatrixLoadTransposed(keys, 2152, 128), s2); s3 = add(kc, q13, kc.simdgroupMatrixLoadTransposed(keys, 3176, 128), s3);
            s0 = add(kc, q14, kc.simdgroupMatrixLoadTransposed(keys, 112, 128), s0); s1 = add(kc, q14, kc.simdgroupMatrixLoadTransposed(keys, 1136, 128), s1);
            s2 = add(kc, q14, kc.simdgroupMatrixLoadTransposed(keys, 2160, 128), s2); s3 = add(kc, q14, kc.simdgroupMatrixLoadTransposed(keys, 3184, 128), s3);
            s0 = add(kc, q15, kc.simdgroupMatrixLoadTransposed(keys, 120, 128), s0); s1 = add(kc, q15, kc.simdgroupMatrixLoadTransposed(keys, 1144, 128), s1);
            s2 = add(kc, q15, kc.simdgroupMatrixLoadTransposed(keys, 2168, 128), s2); s3 = add(kc, q15, kc.simdgroupMatrixLoadTransposed(keys, 3192, 128), s3);
            kc.simdgroupMatrixStore(s0, shares, mine + 0, 32); kc.simdgroupMatrixStore(s1, shares, mine + 8, 32);
            kc.simdgroupMatrixStore(s2, shares, mine + 16, 32); kc.simdgroupMatrixStore(s3, shares, mine + 24, 32);
            kc.localBarrier();
            int below = (key + lane) / wide - fromRow;
            int col = (key + lane) % wide;
            boolean inRow = key + lane < seen & below >= 0 & below < Nearby.SEEN;
            float e0 = share(inRow, col - from0, shares[mine + 0 + lane]);
            float e1 = share(inRow, col - from1, shares[mine + 32 + lane]);
            float e2 = share(inRow, col - from2, shares[mine + 64 + lane]);
            float e3 = share(inRow, col - from3, shares[mine + 96 + lane]);
            float e4 = share(inRow, col - from4, shares[mine + 128 + lane]);
            float e5 = share(inRow, col - from5, shares[mine + 160 + lane]);
            float e6 = share(inRow, col - from6, shares[mine + 192 + lane]);
            float e7 = share(inRow, col - from7, shares[mine + 224 + lane]);
            shares[mine + 0 + lane] = e0;
            t0 += e0;
            shares[mine + 32 + lane] = e1;
            t1 += e1;
            shares[mine + 64 + lane] = e2;
            t2 += e2;
            shares[mine + 96 + lane] = e3;
            t3 += e3;
            shares[mine + 128 + lane] = e4;
            t4 += e4;
            shares[mine + 160 + lane] = e5;
            t5 += e5;
            shares[mine + 192 + lane] = e6;
            t6 += e6;
            shares[mine + 224 + lane] = e7;
            t7 += e7;
            kc.localBarrier();
            Matrix8x8Float p0 = kc.simdgroupMatrixLoad(shares, mine + 0, 32); Matrix8x8Float p1 = kc.simdgroupMatrixLoad(shares, mine + 8, 32);
            Matrix8x8Float p2 = kc.simdgroupMatrixLoad(shares, mine + 16, 32); Matrix8x8Float p3 = kc.simdgroupMatrixLoad(shares, mine + 24, 32);
            o0 = add(kc, p0, kc.simdgroupMatrixLoad(values, 0, 128), o0); o0 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1024, 128), o0);
            o0 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2048, 128), o0); o0 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3072, 128), o0);
            o1 = add(kc, p0, kc.simdgroupMatrixLoad(values, 8, 128), o1); o1 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1032, 128), o1);
            o1 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2056, 128), o1); o1 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3080, 128), o1);
            o2 = add(kc, p0, kc.simdgroupMatrixLoad(values, 16, 128), o2); o2 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1040, 128), o2);
            o2 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2064, 128), o2); o2 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3088, 128), o2);
            o3 = add(kc, p0, kc.simdgroupMatrixLoad(values, 24, 128), o3); o3 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1048, 128), o3);
            o3 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2072, 128), o3); o3 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3096, 128), o3);
            o4 = add(kc, p0, kc.simdgroupMatrixLoad(values, 32, 128), o4); o4 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1056, 128), o4);
            o4 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2080, 128), o4); o4 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3104, 128), o4);
            o5 = add(kc, p0, kc.simdgroupMatrixLoad(values, 40, 128), o5); o5 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1064, 128), o5);
            o5 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2088, 128), o5); o5 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3112, 128), o5);
            o6 = add(kc, p0, kc.simdgroupMatrixLoad(values, 48, 128), o6); o6 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1072, 128), o6);
            o6 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2096, 128), o6); o6 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3120, 128), o6);
            o7 = add(kc, p0, kc.simdgroupMatrixLoad(values, 56, 128), o7); o7 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1080, 128), o7);
            o7 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2104, 128), o7); o7 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3128, 128), o7);
            o8 = add(kc, p0, kc.simdgroupMatrixLoad(values, 64, 128), o8); o8 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1088, 128), o8);
            o8 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2112, 128), o8); o8 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3136, 128), o8);
            o9 = add(kc, p0, kc.simdgroupMatrixLoad(values, 72, 128), o9); o9 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1096, 128), o9);
            o9 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2120, 128), o9); o9 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3144, 128), o9);
            o10 = add(kc, p0, kc.simdgroupMatrixLoad(values, 80, 128), o10); o10 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1104, 128), o10);
            o10 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2128, 128), o10); o10 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3152, 128), o10);
            o11 = add(kc, p0, kc.simdgroupMatrixLoad(values, 88, 128), o11); o11 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1112, 128), o11);
            o11 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2136, 128), o11); o11 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3160, 128), o11);
            o12 = add(kc, p0, kc.simdgroupMatrixLoad(values, 96, 128), o12); o12 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1120, 128), o12);
            o12 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2144, 128), o12); o12 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3168, 128), o12);
            o13 = add(kc, p0, kc.simdgroupMatrixLoad(values, 104, 128), o13); o13 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1128, 128), o13);
            o13 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2152, 128), o13); o13 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3176, 128), o13);
            o14 = add(kc, p0, kc.simdgroupMatrixLoad(values, 112, 128), o14); o14 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1136, 128), o14);
            o14 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2160, 128), o14); o14 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3184, 128), o14);
            o15 = add(kc, p0, kc.simdgroupMatrixLoad(values, 120, 128), o15); o15 = add(kc, p1, kc.simdgroupMatrixLoad(values, 1144, 128), o15);
            o15 = add(kc, p2, kc.simdgroupMatrixLoad(values, 2168, 128), o15); o15 = add(kc, p3, kc.simdgroupMatrixLoad(values, 3192, 128), o15);
            kc.localBarrier();
        }
        // a matrix with one over the total of each row on its diagonal
        float all0 = kc.simdSum(t0);
        shares[mine + 0 + lane] = lane == 0 ? 1.0f / all0 : 0.0f;
        float all1 = kc.simdSum(t1);
        shares[mine + 32 + lane] = lane == 1 ? 1.0f / all1 : 0.0f;
        float all2 = kc.simdSum(t2);
        shares[mine + 64 + lane] = lane == 2 ? 1.0f / all2 : 0.0f;
        float all3 = kc.simdSum(t3);
        shares[mine + 96 + lane] = lane == 3 ? 1.0f / all3 : 0.0f;
        float all4 = kc.simdSum(t4);
        shares[mine + 128 + lane] = lane == 4 ? 1.0f / all4 : 0.0f;
        float all5 = kc.simdSum(t5);
        shares[mine + 160 + lane] = lane == 5 ? 1.0f / all5 : 0.0f;
        float all6 = kc.simdSum(t6);
        shares[mine + 192 + lane] = lane == 6 ? 1.0f / all6 : 0.0f;
        float all7 = kc.simdSum(t7);
        shares[mine + 224 + lane] = lane == 7 ? 1.0f / all7 : 0.0f;
        kc.localBarrier();
        Matrix8x8Float whole = kc.simdgroupMatrixLoad(shares, mine, 32);
        Matrix8x8Float zero = kc.simdgroupMatrixZero();
        int to = ((row * cols + left) * heads + head) * Nearby.HEAD + lane;
        int next = heads * Nearby.HEAD;
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o0, zero), shares, mine + 0, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o1, zero), shares, mine + 8, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o2, zero), shares, mine + 16, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o3, zero), shares, mine + 24, 32);
        kc.localBarrier();
        for (int i = 0; i < 8; i++) {
            y.set(to + 0 + i * next, new HalfFloat(shares[mine + i * 32 + lane]));
        }
        kc.localBarrier();
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o4, zero), shares, mine + 0, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o5, zero), shares, mine + 8, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o6, zero), shares, mine + 16, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o7, zero), shares, mine + 24, 32);
        kc.localBarrier();
        for (int i = 0; i < 8; i++) {
            y.set(to + 32 + i * next, new HalfFloat(shares[mine + i * 32 + lane]));
        }
        kc.localBarrier();
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o8, zero), shares, mine + 0, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o9, zero), shares, mine + 8, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o10, zero), shares, mine + 16, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o11, zero), shares, mine + 24, 32);
        kc.localBarrier();
        for (int i = 0; i < 8; i++) {
            y.set(to + 64 + i * next, new HalfFloat(shares[mine + i * 32 + lane]));
        }
        kc.localBarrier();
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o12, zero), shares, mine + 0, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o13, zero), shares, mine + 8, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o14, zero), shares, mine + 16, 32);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o15, zero), shares, mine + 24, 32);
        kc.localBarrier();
        for (int i = 0; i < 8; i++) {
            y.set(to + 96 + i * next, new HalfFloat(shares[mine + i * 32 + lane]));
        }
    }
}

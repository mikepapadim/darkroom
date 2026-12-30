package darkroom;

import ai.beestream.jitnn.CustomOp;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.enums.MMAShape;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * Attention in which every row of a long table sees every row, on the tensor cores of an NVIDIA GPU. What keeps the GPU waiting there is the reading of keys
 * and values: 256 threads work for 128 rows and one head, and read them once for all of these, after another kernel has put them in the order in which they
 * are needed. The way the numbers lie in the shared memory, and how the
 * largest score so far is kept, follow FlashMma of jitNN, Copyright 2026 Beestream Ltd., Apache License 2.0.
 * <p>
 * One row can stand for many that are all the same: its score counts so many times.
 */
final class Together {

    private static final int HEAD = Blocks.HEAD;
    private static final int THREADS = 256;
    private static final int ASKING = 128;
    /** Keys and values pass by so many rows at a time. In pairs of numbers, that is a part each. */
    private static final int SEEN = 64;
    private static final int PART = SEEN * HEAD / 2;
    private static final float NEVER = -3.0e38f;

    private Together() {
    }

    private static final CustomOp SEE = CustomOp.builder("darkroomTogether").inputs(DType.F16).output((in, a) -> Shape.of(1, in[0].dim(1), in[0].dim(2) / 3), DType.F16).launch((e, n) -> {
        HalfFloatArray table = e.f16(n.in(0));
        HalfFloatArray y = e.f16(n.out(0));
        int rows = n.in(0).dim(1);
        int heads = n.in(0).dim(2) / 3 / HEAD;
        int one = n.iattr[0];
        float more = (float) Math.log(n.iattr[1]);
        int parts = Math.ceilDiv(rows, SEEN);
        int all = heads * parts * 2 * PART;
        FloatArray lined = e.sharedScratch("darkroomLined", all);
        e.task(Emitter.grid1D(all), (g, id) -> g.task(id, Together::lined, e.context(), table, lined, heads, rows, parts, all));
        e.task(Emitter.blocks1D(heads * Math.ceilDiv(rows, ASKING), THREADS), (g, id) -> g.task(id, Together::together, e.context(), table, lined, y, heads, rows, parts, one, more));
    }).build();

    /**
     * @param table questions, keys and values of each row, one after the other, and of each its heads: [1, rows, 3 * width]
     * @param one   a row that stands for {@code many}
     */
    static Tensor see(Tensor table, int one, int many) {
        return SEE.apply(new int[] {one, many}, new float[0], table);
    }

    /**
     * For each head and each 64 rows, the keys and then the values, two numbers of 16 bits in the place of one of 32. Keys: 4 x 8 pieces of 16 numbers x 8 rows.
     * Values: 4 x 8 pieces of 16 rows x 8 numbers.
     */
    static void lined(KernelContext kc, HalfFloatArray table, FloatArray y, int heads, int rows, int parts, int all) {
        int at = Kernels.one(kc, all);
        int i = at % PART;
        int part = at / (2 * PART);
        int first = part % parts * SEEN;
        int head = part / parts;
        int width = 3 * heads * HEAD;
        int piece = i / 64;
        int deep = i / 4 % 16;
        int both;
        if (at / PART % 2 == 0) {
            int k = first + piece % 8 * 8 + i % 4 * 2;
            both = two(table, k * width + (heads + head) * HEAD + piece / 8 * 16 + deep, width, k < rows, k + 1 < rows);
        } else {
            int v = first + piece / 8 * 16 + deep;
            both = two(table, v * width + (2 * heads + head) * HEAD + piece % 8 * 8 + i % 4 * 2, 1, v < rows, v < rows);
        }
        y.set(at, Float.intBitsToFloat(both));
    }

    static void together(KernelContext kc, HalfFloatArray table, FloatArray lined, HalfFloatArray y, int heads, int rows, int parts, int one, float more) {
        int[] shares = kc.allocateIntLocalArray(4096); // the questions first, until they are in the registers
        int[] asked = kc.allocateIntLocalArray(PART);
        int[] told = kc.allocateIntLocalArray(PART);
        float[] row = kc.allocateFloatLocalArray(512);
        int thread = kc.localIdx;
        int lane = thread % 32;
        int warp = thread / 32;
        int four = lane % 4;
        int above = lane / 4; // each thread holds numbers of two rows: this one, and the one 8 further down

        int blocks = (rows + ASKING - 1) / ASKING;
        int head = kc.groupIdx / blocks;
        int top = kc.groupIdx % blocks * ASKING;
        int width = 3 * heads * HEAD;

        // 8 x 4 pieces of 16 rows x 16 numbers, two numbers together
        for (int i = thread; i < 4096; i += THREADS) {
            int piece = i / 128;
            int r = top + piece / 4 * 16 + i / 8 % 16;
            shares[i] = two(table, r * width + head * HEAD + piece % 4 * 16 + i % 8 * 2, 1, r < rows, r < rows);
        }
        kc.localBarrier();
        HalfFloat[] q0 = kc.mmaLoadA(shares, 16, (warp * 4) * 512);
        HalfFloat[] q1 = kc.mmaLoadA(shares, 16, (warp * 4 + 1) * 512);
        HalfFloat[] q2 = kc.mmaLoadA(shares, 16, (warp * 4 + 2) * 512);
        HalfFloat[] q3 = kc.mmaLoadA(shares, 16, (warp * 4 + 3) * 512);
        kc.localBarrier();

        int mine = warp * 16 + above;
        float[] score = new float[32];
        float[] sum = new float[32];
        for (int i = 0; i < 32; i++) {
            sum[i] = 0;
        }
        float mostA = NEVER;
        float mostB = NEVER;
        float allA = 0;
        float allB = 0;

        for (int first = 0; first < rows; first += SEEN) {
            int part = (head * parts + first / SEEN) * 2 * PART;
            for (int i = thread; i < PART; i += THREADS) {
                asked[i] = Float.floatToRawIntBits(lined.get(part + i));
                told[i] = Float.floatToRawIntBits(lined.get(part + PART + i));
            }
            kc.localBarrier();
            float newA = NEVER;
            float newB = NEVER;
            for (int n = 0; n < 8; n++) {
                float[] s = kc.mmaFragment(0.0f);
                s = kc.mma(q0, kc.mmaLoadB(asked, 16, n * 256), s, MMAShape.M16N8K16);
                s = kc.mma(q1, kc.mmaLoadB(asked, 16, (8 + n) * 256), s, MMAShape.M16N8K16);
                s = kc.mma(q2, kc.mmaLoadB(asked, 16, (16 + n) * 256), s, MMAShape.M16N8K16);
                s = kc.mma(q3, kc.mmaLoadB(asked, 16, (24 + n) * 256), s, MMAShape.M16N8K16);
                int k = first + n * 8 + four * 2;
                score[4 * n] = score(s[0], k, rows, one, more);
                score[4 * n + 1] = score(s[1], k + 1, rows, one, more);
                score[4 * n + 2] = score(s[2], k, rows, one, more);
                score[4 * n + 3] = score(s[3], k + 1, rows, one, more);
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
            for (int n = 0; n < 8; n++) {
                float a = TornadoMath.exp(score[4 * n] - mostA);
                float b = TornadoMath.exp(score[4 * n + 1] - mostA);
                float c = TornadoMath.exp(score[4 * n + 2] - mostB);
                float d = TornadoMath.exp(score[4 * n + 3] - mostB);
                allA += a + b;
                allB += c + d;
                int to = (warp * 4 + n / 2) * 128 + above * 8 + n % 2 * 4 + four;
                shares[to] = two(a, b);
                shares[to + 64] = two(c, d);
            }
            kc.localBarrier();
            HalfFloat[] p0 = kc.mmaLoadA(shares, 16, (warp * 4) * 512);
            HalfFloat[] p1 = kc.mmaLoadA(shares, 16, (warp * 4 + 1) * 512);
            HalfFloat[] p2 = kc.mmaLoadA(shares, 16, (warp * 4 + 2) * 512);
            HalfFloat[] p3 = kc.mmaLoadA(shares, 16, (warp * 4 + 3) * 512);
            for (int n = 0; n < 8; n++) {
                float[] s = kc.mmaFragment(0.0f);
                s = kc.mma(p0, kc.mmaLoadB(told, 16, n * 256), s, MMAShape.M16N8K16);
                s = kc.mma(p1, kc.mmaLoadB(told, 16, (8 + n) * 256), s, MMAShape.M16N8K16);
                s = kc.mma(p2, kc.mmaLoadB(told, 16, (16 + n) * 256), s, MMAShape.M16N8K16);
                s = kc.mma(p3, kc.mmaLoadB(told, 16, (24 + n) * 256), s, MMAShape.M16N8K16);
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
        int r = top + mine;
        int to = (r * heads + head) * HEAD + four * 2;
        int next = 8 * heads * HEAD;
        for (int n = 0; n < 8; n++) {
            if (r < rows) {
                y.set(to + n * 8, new HalfFloat(sum[4 * n] / allA));
                y.set(to + n * 8 + 1, new HalfFloat(sum[4 * n + 1] / allA));
            }
            if (r + 8 < rows) {
                y.set(to + next + n * 8, new HalfFloat(sum[4 * n + 2] / allB));
                y.set(to + next + n * 8 + 1, new HalfFloat(sum[4 * n + 3] / allB));
            }
        }
    }

    private static float score(float product, int k, int rows, int one, float more) {
        float score = product * 0.125f; // one over the root of 64
        if (k == one) {
            score += more;
        }
        if (k >= rows) {
            score = NEVER;
        }
        return score;
    }

    private static float most(float[] of, int at) {
        return TornadoMath.max(TornadoMath.max(of[at], of[at + 1]), TornadoMath.max(of[at + 2], of[at + 3]));
    }

    /** Two numbers of 16 bits side by side, or zeros. */
    private static int two(HalfFloatArray x, int first, int apart, boolean one, boolean other) {
        int both = 0;
        if (one) {
            both = x.get(first).getHalfFloatValue() & 0xFFFF;
        }
        if (other) {
            both |= (x.get(first + apart).getHalfFloatValue() & 0xFFFF) << 16;
        }
        return both;
    }

    private static int two(float first, float second) {
        return new HalfFloat(first).getHalfFloatValue() & 0xFFFF | (new HalfFloat(second).getHalfFloatValue() & 0xFFFF) << 16;
    }
}

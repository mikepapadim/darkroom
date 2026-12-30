package darkroom;

import ai.beestream.jitnn.CustomOp;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import ai.beestream.jitnn.ops.Gguf;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.matrix.Matrix8x8Float;
import uk.ac.manchester.tornado.api.types.matrix.Matrix8x8Half;
import uk.ac.manchester.tornado.api.types.vectors.Half4;

/**
 * GPU kernels for Apple silicon. They multiply blocks of 8 x 8 numbers with the matrix instructions of Metal, which 32 threads (a simdgroup) call
 * together. The factors have 16 bits and the sums 32. A kernel cannot count through its registers, so the blocks have names: {@code c21} is the
 * third block down and the second across.
 */
final class Metal {

    /** Four simdgroups work together. They share the factors, which the threads first copy side by side, since the memory of the GPU is far. */
    private static final int THREADS = 128;
    private static final int GROUPS = 32;
    /** In attention eight simdgroups share the keys and values, which took 28% less time than four on an M4 Pro. */
    private static final int LOOKING = 256;
    /**
     * Rows are as long as some pieces of 16 numbers. The kernels get the number of pieces: then Metal's compiler knows that a row starts at a
     * multiple of 16, and copies 8 numbers at once. Without that, a step of the painter took 20% longer.
     */
    private static final int PIECE = 16;

    private static final float SCALE = 0.088388347648f; // 1 / sqrt(128)
    private static final float NEVER = -3.0e30f;

    private Metal() {
    }

    /** x [rows, k] times the transpose of the weight [n, k], in 32 bits. There must be at least 64 rows and 64 n, and k is a multiple of 16. */
    private static final CustomOp PRODUCT = CustomOp.builder("darkroomMetalProduct").inputs(DType.F16, DType.F16).output((in, a) -> Shape.of(in[0].dim(0), in[1].dim(0)), DType.F32).launch((e, n) -> {
        int rows = n.in(0).dim(0);
        int pieces = n.in(0).dim(1) / PIECE;
        int cols = n.in(1).dim(0);
        HalfFloatArray x = e.f16(n.in(0));
        HalfFloatArray weight = e.f16(n.in(1));
        FloatArray y = e.f32(n.out(0));
        e.task(Emitter.blocks1D(Emitter.ceilDiv(rows, 64) * Emitter.ceilDiv(cols, 64), THREADS), (g, id) -> g.task(id, Metal::product, e.context(), x, weight, y, rows, cols, pieces));
    }).build();

    /** Weights of 4 bits (Q4_K) in 16 bits. */
    private static final CustomOp UNPACKED = CustomOp.builder("darkroomMetalUnpacked").inputs(DType.Q4_K).output((in, a) -> in[0].shape(), DType.F16).launch((e, n) -> {
        int runs = n.out(0).numel() / 32;
        ByteArray packed = e.blocks(n.in(0));
        HalfFloatArray y = e.f16(n.out(0));
        e.task(Emitter.grid1D(runs), (g, id) -> g.task(id, Metal::unpacked, e.context(), packed, y, runs, 32, 32, 0));
    }).build();

    /**
     * Attention for a table whose rows [1, words, width] start with the question, key and value of all heads, 128 numbers each. Inputs: the table, the scales of the
     * norms of questions and keys, and the cosine and sine of 64 angles for each word.
     */
    private static final CustomOp WIDE_ATTENTION = CustomOp.builder("darkroomMetalWideAttention").inputs(DType.F32, DType.F32, DType.F32, DType.F32, DType.F32).output((in, a) -> Shape.of(1, in[0].dim(1), a[0] * 128), DType.F32).launch((e, n) -> {
        int words = n.in(0).dim(1);
        int width = n.in(0).dim(2);
        int heads = n.iattr[0];
        int padded = Emitter.ceilDiv(words, 32) * 32;
        int vectors = heads * padded;
        FloatArray from = e.f32(n.in(0));
        FloatArray cos = e.f32(n.in(3));
        FloatArray sin = e.f32(n.in(4));
        var byHead = new HalfFloatArray[3];
        for (int i = 0; i < 3; i++) {
            int part = i;
            FloatArray scale = e.f32(n.in(i == 0 ? 1 : 2)); // values have no norm
            HalfFloatArray to = e.sharedScratchF16("darkroomMetalByHead" + i, vectors * 128);
            byHead[i] = to;
            e.task(Emitter.blocks1D(vectors, 32), (g, id) -> g.task(id, Metal::normedByHead, e.context(), from, scale, cos, sin, to, words, padded, heads, width, part));
        }
        HalfFloatArray q = byHead[0];
        HalfFloatArray k = byHead[1];
        HalfFloatArray v = byHead[2];
        FloatArray y = e.f32(n.out(0));
        e.task(Emitter.blocks1D(heads * Emitter.ceilDiv(words, 64), LOOKING), (g, id) -> g.task(id, Metal::attention, e.context(), q, k, v, y, words, padded, heads, 0));
    }).build();

    /** What attention saw [1, words, seen], and beside it the gated numbers that follow the first 3 * seen of the wide table, in 16 bits. */
    private static final CustomOp BESIDE = CustomOp.builder("darkroomMetalBeside").inputs(DType.F32, DType.F32)
            .output((in, a) -> Shape.of(1, in[0].dim(1), in[0].dim(2) + (in[1].dim(2) - 3 * in[0].dim(2)) / 2), DType.F16).launch((e, n) -> {
                int total = n.out(0).numel();
                int width = n.out(0).dim(2);
                int seen = n.in(0).dim(2);
                int wide = n.in(1).dim(2);
                FloatArray a = e.f32(n.in(0));
                FloatArray x = e.f32(n.in(1));
                HalfFloatArray y = e.f16(n.out(0));
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Metal::beside, e.context(), a, x, y, total, width, seen, wide));
            }).build();

    /** Questions, keys and values [1, words, heads, 128], and the cosine and sine of 64 angles for each word; every word looks at every word. */
    private static final CustomOp ATTENTION = CustomOp.builder("darkroomMetalAttention").inputs(DType.F32, DType.F32, DType.F32, DType.F32, DType.F32).output((in, a) -> in[0].shape(), DType.F32).launch((e, n) -> {
        int words = n.in(0).dim(1);
        int heads = n.in(0).dim(2);
        int padded = Emitter.ceilDiv(words, 32) * 32;
        int numbers = heads * padded * 128;
        FloatArray cos = e.f32(n.in(3));
        FloatArray sin = e.f32(n.in(4));
        var byHead = new HalfFloatArray[3];
        for (int i = 0; i < 3; i++) {
            int turn = i < 2 ? n.iattr[0] : 0;
            FloatArray from = e.f32(n.in(i));
            HalfFloatArray to = e.sharedScratchF16("darkroomMetalByHead" + i, numbers);
            byHead[i] = to;
            e.task(Emitter.grid1D(numbers), (g, id) -> g.task(id, Metal::byHead, e.context(), from, cos, sin, to, numbers, words, padded, heads, turn));
        }
        HalfFloatArray q = byHead[0];
        HalfFloatArray k = byHead[1];
        HalfFloatArray v = byHead[2];
        FloatArray y = e.f32(n.out(0));
        e.task(Emitter.blocks1D(heads * Emitter.ceilDiv(words, 64), LOOKING), (g, id) -> g.task(id, Metal::attention, e.context(), q, k, v, y, words, padded, heads, 0));
    }).build();

    /** Questions, keys and values of each word [1, words, 3 * heads * 128] side by side, normalised and turned already. Their scores may be of any size. */
    private static final CustomOp PACKED_ATTENTION = CustomOp.builder("darkroomMetalPackedAttention").inputs(DType.F16).output((in, a) -> Shape.of(1, in[0].dim(1), in[0].dim(2) / 3), DType.F32).launch((e, n) -> {
        int words = n.in(0).dim(1);
        int heads = n.in(0).dim(2) / 3 / 128;
        int padded = Emitter.ceilDiv(words, 32) * 32;
        int numbers = heads * padded * 128;
        HalfFloatArray from = e.f16(n.in(0));
        var byHead = new HalfFloatArray[3];
        for (int i = 0; i < 3; i++) {
            int part = i;
            HalfFloatArray to = e.sharedScratchF16("darkroomMetalByHead" + i, numbers);
            byHead[i] = to;
            e.task(Emitter.grid1D(numbers), (g, id) -> g.task(id, Metal::partByHead, e.context(), from, to, numbers, words, padded, heads, part));
        }
        HalfFloatArray q = byHead[0];
        HalfFloatArray k = byHead[1];
        HalfFloatArray v = byHead[2];
        FloatArray y = e.f32(n.out(0));
        e.task(Emitter.blocks1D(heads * Emitter.ceilDiv(words, 64), LOOKING), (g, id) -> g.task(id, Metal::attention, e.context(), q, k, v, y, words, padded, heads, 1));
    }).build();

    private static final CustomOp GATED = CustomOp.builder("darkroomMetalGated").inputs(DType.F32).output((in, a) -> Shape.of(in[0].dim(0), in[0].dim(1), in[0].dim(2) / 2), DType.F32).launch((e, n) -> {
        int total = n.out(0).numel();
        int width = n.out(0).dim(2);
        FloatArray x = e.f32(n.in(0));
        FloatArray y = e.f32(n.out(0));
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Metal::gated, e.context(), x, y, total, width));
    }).build();

    /** Group norm over the whole picture [1, rows, cols, channels], then SiLU, if the first attribute is 1. The second is the width of an empty border. */
    private static final CustomOp NORM = CustomOp.builder("darkroomMetalNorm").inputs(DType.F16, DType.F32, DType.F32)
            .output((in, a) -> Shape.of(1, in[0].dim(1) + 2 * a[1], in[0].dim(2) + 2 * a[1], in[0].dim(3)), DType.F16).launch((e, n) -> {
                int rows = n.in(0).dim(1);
                int cols = n.in(0).dim(2);
                int channels = n.in(0).dim(3);
                int total = n.out(0).numel();
                int silu = n.iattr[0];
                int border = n.iattr[1];
                HalfFloatArray x = e.f16(n.in(0));
                FloatArray weight = e.f32(n.in(1));
                FloatArray bias = e.f32(n.in(2));
                HalfFloatArray y = e.f16(n.out(0));
                FloatArray ofLines = e.scratch(2 * GROUPS * rows);
                FloatArray ofGroups = e.scratch(2 * GROUPS);
                e.task(Emitter.grid1D(GROUPS * rows), (g, id) -> g.task(id, Metal::lineStatistics, e.context(), x, ofLines, GROUPS, rows, cols, channels));
                e.task(Emitter.grid1D(GROUPS), (g, id) -> g.task(id, Kernels::groupStatistics, e.context(), ofLines, ofGroups, GROUPS, rows));
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Metal::norm, e.context(), x, ofGroups, weight, bias, y, total, rows, cols, channels, border, silu));
            }).build();

    /** Every point becomes as many points down and across as the first attribute says. An empty border of one point follows the picture, and with 1 as the second attribute also goes before it. */
    private static final CustomOp ENLARGE = CustomOp.builder("darkroomMetalEnlarge").inputs(DType.F16)
            .output((in, a) -> Shape.of(1, in[0].dim(1) * a[0] + 1 + a[1], in[0].dim(2) * a[0] + 1 + a[1], in[0].dim(3)), DType.F16).launch((e, n) -> {
                int rows = n.in(0).dim(1);
                int cols = n.in(0).dim(2);
                int channels = n.in(0).dim(3);
                int total = n.out(0).numel();
                int times = n.iattr[0];
                int before = n.iattr[1];
                HalfFloatArray x = e.f16(n.in(0));
                HalfFloatArray y = e.f16(n.out(0));
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Metal::enlarge, e.context(), x, y, total, rows, cols, channels, times, before));
            }).build();

    /**
     * A convolution of a picture that has its border already. Inputs: x, which may have more
     * channels than the weight looks at, the weight [out, size * size, in] with in a multiple of 16 and out one of 64, and the bias. Attributes: the size, and
     * how many points the weight moves on each time.
     */
    private static final CustomOp CONVOLUTION = CustomOp.builder("darkroomMetalConvolution").inputs(DType.F16, DType.F16, DType.F32)
            .output((in, a) -> Shape.of(1, (in[0].dim(1) - a[0]) / a[1] + 1, (in[0].dim(2) - a[0]) / a[1] + 1, in[1].dim(0)), DType.F16).launch((e, n) -> {
                int size = n.iattr[0];
                int stride = n.iattr[1];
                int wide = n.in(0).dim(2);
                int rows = n.out(0).dim(1);
                int cols = n.out(0).dim(2);
                int channels = n.in(0).dim(3) / PIECE;
                int in = n.in(1).dim(2) / PIECE;
                int out = n.out(0).dim(3);
                HalfFloatArray x = e.f16(n.in(0));
                HalfFloatArray weight = e.f16(n.in(1));
                FloatArray bias = e.f32(n.in(2));
                HalfFloatArray y = e.f16(n.out(0));
                int runs = rows * Emitter.ceilDiv(cols, 8);
                e.task(Emitter.blocks1D(Emitter.ceilDiv(runs, 8) * (out / 64), THREADS), (g, id) -> g.task(id, Metal::convolution, e.context(), x, weight, bias, y, rows, cols, wide, channels, in, out, size, stride));
            }).build();

    /** Rows that {@link #product} needs. */
    static final int FEWEST = 64;

    static Tensor product(Tensor x, Tensor weight) {
        if (x.dim(0) < FEWEST || weight.dim(0) < 64 || x.dim(1) % 16 != 0) {
            throw new IllegalArgumentException("no Metal product for " + x.shape() + " and " + weight.shape());
        }
        return PRODUCT.apply(x, weight);
    }

    /**
     * x [rows, in] times the transpose of the weight [out, in], all in 16 bits, inside another operation. The limits are those of {@link #product}.
     *
     * @param bias for each column, or null
     */
    static void halfProduct(Emitter e, HalfFloatArray x, HalfFloatArray weight, HalfFloatArray y, FloatArray bias, int rows, int out, int in, boolean gelu) {
        if (rows < FEWEST || out < 64 || in % PIECE != 0) {
            throw new IllegalArgumentException("no Metal product for " + rows + " rows and a weight of " + out + " x " + in);
        }
        FloatArray more = bias == null ? e.constantF32(new float[out]) : bias;
        int groups = Emitter.ceilDiv(rows, 64) * Emitter.ceilDiv(out, 64);
        int pieces = in / PIECE;
        int after = gelu ? 1 : 0;
        e.task(Emitter.blocks1D(groups, THREADS), (g, id) -> g.task(id, Metal::halfProduct, e.context(), x, weight, more, y, rows, out, pieces, after));
    }

    static Tensor packedAttention(Tensor packed) {
        return PACKED_ATTENTION.apply(packed);
    }

    static Tensor unpacked(Tensor weight) {
        return weight.dtype() == DType.Q4_K ? UNPACKED.apply(weight) : Gguf.dequantize(weight).half();
    }

    /** What the heads saw, and beside it the gated numbers. Each row of the table has questions, keys, values and the numbers to gate. */
    static Tensor attentionBesideGated(Tensor wide, Tensor ofQuestions, Tensor ofKeys, Tensor cos, Tensor sin, int heads) {
        return BESIDE.apply(WIDE_ATTENTION.apply(new int[] {heads}, new float[0], wide, ofQuestions, ofKeys, cos, sin), wide);
    }

    static Tensor attention(Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin) {
        return ATTENTION.apply(new int[] {1}, new float[0], q, k, v, cos, sin);
    }

    /** The same, but a number is turned with the one 64 places away. */
    static Tensor attentionInHalves(Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin) {
        return ATTENTION.apply(new int[] {64}, new float[0], q, k, v, cos, sin);
    }

    static Tensor gated(Tensor x) {
        return GATED.apply(x);
    }

    static Tensor norm(Tensor x, Tensor weight, Tensor bias, boolean silu, int border) {
        return NORM.apply(new int[] {silu ? 1 : 0, border}, new float[0], x, weight, bias);
    }

    static Tensor enlarge(Tensor x, int times) {
        return ENLARGE.apply(new int[] {times, 1}, new float[0], x);
    }

    /** An empty row below the picture, and an empty column to its right. */
    static Tensor edged(Tensor x) {
        return ENLARGE.apply(new int[] {1, 0}, new float[0], x);
    }

    static Tensor convolution(Tensor x, Tensor weight, Tensor bias, int size, int stride) {
        return CONVOLUTION.apply(new int[] {size, stride}, new float[0], x, weight, bias);
    }

    private static Matrix8x8Float add(KernelContext kc, Matrix8x8Half a, Matrix8x8Half b, Matrix8x8Float sum) {
        return kc.simdgroupMatrixMultiplyAccumulate(a, b, sum);
    }

    private static Matrix8x8Float add(KernelContext kc, Matrix8x8Float a, Matrix8x8Half b, Matrix8x8Float sum) {
        return kc.simdgroupMatrixMultiplyAccumulate(a, b, sum);
    }

    /**
     * 64 rows and 64 columns of the product, 32 x 32 for each simdgroup. The last ones move back to fit, and then count some numbers twice. Three things save 4% of
     * the time, as in tornado-blas: the next factors come from the far memory while these are multiplied, rows in the near memory are 4 numbers longer than
     * needed, so that threads meet less often in one bank, and the weight lies there the way the product wants it.
     */
    static void product(KernelContext kc, HalfFloatArray x, HalfFloatArray weight, FloatArray y, int rows, int cols, int pieces) {
        int k = pieces * PIECE;
        HalfFloat[] a = kc.allocateHalfFloatLocalArray(64 * 20);
        HalfFloat[] b = kc.allocateHalfFloatLocalArray(16 * 68);
        int thread = kc.localIdx;
        int across = (cols + 63) / 64;
        int row = TornadoMath.min(kc.groupIdx / across * 64, rows - 64);
        int col = TornadoMath.min(kc.groupIdx % across * 64, cols - 64);
        int down = thread / 64 * 32;
        int right = thread / 32 % 2 * 32;
        // each thread brings 4 numbers of two rows
        int line = thread / 4;
        int place = thread % 4 * 4;
        int fromX = (row + line) * k + place;
        int fromWeight = (col + line) * k + place;
        int further = 32 * k;
        Half4 x0 = x.getHalf4(fromX);
        Half4 x1 = x.getHalf4(fromX + further);
        Half4 w0 = weight.getHalf4(fromWeight);
        Half4 w1 = weight.getHalf4(fromWeight + further);
        Matrix8x8Float c00 = kc.simdgroupMatrixZero(); Matrix8x8Float c01 = kc.simdgroupMatrixZero();
        Matrix8x8Float c02 = kc.simdgroupMatrixZero(); Matrix8x8Float c03 = kc.simdgroupMatrixZero();
        Matrix8x8Float c10 = kc.simdgroupMatrixZero(); Matrix8x8Float c11 = kc.simdgroupMatrixZero();
        Matrix8x8Float c12 = kc.simdgroupMatrixZero(); Matrix8x8Float c13 = kc.simdgroupMatrixZero();
        Matrix8x8Float c20 = kc.simdgroupMatrixZero(); Matrix8x8Float c21 = kc.simdgroupMatrixZero();
        Matrix8x8Float c22 = kc.simdgroupMatrixZero(); Matrix8x8Float c23 = kc.simdgroupMatrixZero();
        Matrix8x8Float c30 = kc.simdgroupMatrixZero(); Matrix8x8Float c31 = kc.simdgroupMatrixZero();
        Matrix8x8Float c32 = kc.simdgroupMatrixZero(); Matrix8x8Float c33 = kc.simdgroupMatrixZero();
        for (int p = 0; p < k; p += 16) {
            a[line * 20 + place] = x0.getX();
            a[line * 20 + place + 1] = x0.getY();
            a[line * 20 + place + 2] = x0.getZ();
            a[line * 20 + place + 3] = x0.getW();
            a[(line + 32) * 20 + place] = x1.getX();
            a[(line + 32) * 20 + place + 1] = x1.getY();
            a[(line + 32) * 20 + place + 2] = x1.getZ();
            a[(line + 32) * 20 + place + 3] = x1.getW();
            b[(place) * 68 + line] = w0.getX();
            b[(place + 1) * 68 + line] = w0.getY();
            b[(place + 2) * 68 + line] = w0.getZ();
            b[(place + 3) * 68 + line] = w0.getW();
            b[(place) * 68 + line + 32] = w1.getX();
            b[(place + 1) * 68 + line + 32] = w1.getY();
            b[(place + 2) * 68 + line + 32] = w1.getZ();
            b[(place + 3) * 68 + line + 32] = w1.getW();
            kc.localBarrier();
            if (p + 16 < k) {
                x0 = x.getHalf4(fromX + p + 16);
                x1 = x.getHalf4(fromX + further + p + 16);
                w0 = weight.getHalf4(fromWeight + p + 16);
                w1 = weight.getHalf4(fromWeight + further + p + 16);
            }
            for (int q = 0; q < 16; q += 8) {
                Matrix8x8Half a0 = kc.simdgroupMatrixLoad(a, (down + 0) * 20 + q, 20);
                Matrix8x8Half a1 = kc.simdgroupMatrixLoad(a, (down + 8) * 20 + q, 20);
                Matrix8x8Half a2 = kc.simdgroupMatrixLoad(a, (down + 16) * 20 + q, 20);
                Matrix8x8Half a3 = kc.simdgroupMatrixLoad(a, (down + 24) * 20 + q, 20);
                Matrix8x8Half b0 = kc.simdgroupMatrixLoad(b, q * 68 + right + 0, 68);
                Matrix8x8Half b1 = kc.simdgroupMatrixLoad(b, q * 68 + right + 8, 68);
                Matrix8x8Half b2 = kc.simdgroupMatrixLoad(b, q * 68 + right + 16, 68);
                Matrix8x8Half b3 = kc.simdgroupMatrixLoad(b, q * 68 + right + 24, 68);
                c00 = add(kc, a0, b0, c00); c01 = add(kc, a0, b1, c01);
                c02 = add(kc, a0, b2, c02); c03 = add(kc, a0, b3, c03);
                c10 = add(kc, a1, b0, c10); c11 = add(kc, a1, b1, c11);
                c12 = add(kc, a1, b2, c12); c13 = add(kc, a1, b3, c13);
                c20 = add(kc, a2, b0, c20); c21 = add(kc, a2, b1, c21);
                c22 = add(kc, a2, b2, c22); c23 = add(kc, a2, b3, c23);
                c30 = add(kc, a3, b0, c30); c31 = add(kc, a3, b1, c31);
                c32 = add(kc, a3, b2, c32); c33 = add(kc, a3, b3, c33);
            }
            kc.localBarrier();
        }
        int at0 = (row + down + 0) * cols + col + right;
        kc.simdgroupMatrixStore(c00, y, at0 + 0, cols); kc.simdgroupMatrixStore(c01, y, at0 + 8, cols);
        kc.simdgroupMatrixStore(c02, y, at0 + 16, cols); kc.simdgroupMatrixStore(c03, y, at0 + 24, cols);
        int at1 = (row + down + 8) * cols + col + right;
        kc.simdgroupMatrixStore(c10, y, at1 + 0, cols); kc.simdgroupMatrixStore(c11, y, at1 + 8, cols);
        kc.simdgroupMatrixStore(c12, y, at1 + 16, cols); kc.simdgroupMatrixStore(c13, y, at1 + 24, cols);
        int at2 = (row + down + 16) * cols + col + right;
        kc.simdgroupMatrixStore(c20, y, at2 + 0, cols); kc.simdgroupMatrixStore(c21, y, at2 + 8, cols);
        kc.simdgroupMatrixStore(c22, y, at2 + 16, cols); kc.simdgroupMatrixStore(c23, y, at2 + 24, cols);
        int at3 = (row + down + 24) * cols + col + right;
        kc.simdgroupMatrixStore(c30, y, at3 + 0, cols); kc.simdgroupMatrixStore(c31, y, at3 + 8, cols);
        kc.simdgroupMatrixStore(c32, y, at3 + 16, cols); kc.simdgroupMatrixStore(c33, y, at3 + 24, cols);
    }

    /** The same as {@link #product}, with a bias, and in 16 bits. The sums meet in the near memory, so that they need no table of 32 bits. */
    static void halfProduct(KernelContext kc, HalfFloatArray x, HalfFloatArray weight, FloatArray bias, HalfFloatArray y, int rows, int cols, int pieces, int gelu) {
        int k = pieces * PIECE;
        HalfFloat[] a = kc.allocateHalfFloatLocalArray(64 * 20);
        HalfFloat[] b = kc.allocateHalfFloatLocalArray(16 * 68);
        float[] sums = kc.allocateFloatLocalArray(64 * 64);
        int thread = kc.localIdx;
        int across = (cols + 63) / 64;
        int row = TornadoMath.min(kc.groupIdx / across * 64, rows - 64);
        int col = TornadoMath.min(kc.groupIdx % across * 64, cols - 64);
        int down = thread / 64 * 32;
        int right = thread / 32 % 2 * 32;
        // each thread brings 4 numbers of two rows
        int line = thread / 4;
        int place = thread % 4 * 4;
        int fromX = (row + line) * k + place;
        int fromWeight = (col + line) * k + place;
        int further = 32 * k;
        Half4 x0 = x.getHalf4(fromX);
        Half4 x1 = x.getHalf4(fromX + further);
        Half4 w0 = weight.getHalf4(fromWeight);
        Half4 w1 = weight.getHalf4(fromWeight + further);
        Matrix8x8Float c00 = kc.simdgroupMatrixZero(); Matrix8x8Float c01 = kc.simdgroupMatrixZero();
        Matrix8x8Float c02 = kc.simdgroupMatrixZero(); Matrix8x8Float c03 = kc.simdgroupMatrixZero();
        Matrix8x8Float c10 = kc.simdgroupMatrixZero(); Matrix8x8Float c11 = kc.simdgroupMatrixZero();
        Matrix8x8Float c12 = kc.simdgroupMatrixZero(); Matrix8x8Float c13 = kc.simdgroupMatrixZero();
        Matrix8x8Float c20 = kc.simdgroupMatrixZero(); Matrix8x8Float c21 = kc.simdgroupMatrixZero();
        Matrix8x8Float c22 = kc.simdgroupMatrixZero(); Matrix8x8Float c23 = kc.simdgroupMatrixZero();
        Matrix8x8Float c30 = kc.simdgroupMatrixZero(); Matrix8x8Float c31 = kc.simdgroupMatrixZero();
        Matrix8x8Float c32 = kc.simdgroupMatrixZero(); Matrix8x8Float c33 = kc.simdgroupMatrixZero();
        for (int p = 0; p < k; p += 16) {
            a[line * 20 + place] = x0.getX();
            a[line * 20 + place + 1] = x0.getY();
            a[line * 20 + place + 2] = x0.getZ();
            a[line * 20 + place + 3] = x0.getW();
            a[(line + 32) * 20 + place] = x1.getX();
            a[(line + 32) * 20 + place + 1] = x1.getY();
            a[(line + 32) * 20 + place + 2] = x1.getZ();
            a[(line + 32) * 20 + place + 3] = x1.getW();
            b[(place) * 68 + line] = w0.getX();
            b[(place + 1) * 68 + line] = w0.getY();
            b[(place + 2) * 68 + line] = w0.getZ();
            b[(place + 3) * 68 + line] = w0.getW();
            b[(place) * 68 + line + 32] = w1.getX();
            b[(place + 1) * 68 + line + 32] = w1.getY();
            b[(place + 2) * 68 + line + 32] = w1.getZ();
            b[(place + 3) * 68 + line + 32] = w1.getW();
            kc.localBarrier();
            if (p + 16 < k) {
                x0 = x.getHalf4(fromX + p + 16);
                x1 = x.getHalf4(fromX + further + p + 16);
                w0 = weight.getHalf4(fromWeight + p + 16);
                w1 = weight.getHalf4(fromWeight + further + p + 16);
            }
            for (int q = 0; q < 16; q += 8) {
                Matrix8x8Half a0 = kc.simdgroupMatrixLoad(a, (down + 0) * 20 + q, 20);
                Matrix8x8Half a1 = kc.simdgroupMatrixLoad(a, (down + 8) * 20 + q, 20);
                Matrix8x8Half a2 = kc.simdgroupMatrixLoad(a, (down + 16) * 20 + q, 20);
                Matrix8x8Half a3 = kc.simdgroupMatrixLoad(a, (down + 24) * 20 + q, 20);
                Matrix8x8Half b0 = kc.simdgroupMatrixLoad(b, q * 68 + right + 0, 68);
                Matrix8x8Half b1 = kc.simdgroupMatrixLoad(b, q * 68 + right + 8, 68);
                Matrix8x8Half b2 = kc.simdgroupMatrixLoad(b, q * 68 + right + 16, 68);
                Matrix8x8Half b3 = kc.simdgroupMatrixLoad(b, q * 68 + right + 24, 68);
                c00 = add(kc, a0, b0, c00); c01 = add(kc, a0, b1, c01);
                c02 = add(kc, a0, b2, c02); c03 = add(kc, a0, b3, c03);
                c10 = add(kc, a1, b0, c10); c11 = add(kc, a1, b1, c11);
                c12 = add(kc, a1, b2, c12); c13 = add(kc, a1, b3, c13);
                c20 = add(kc, a2, b0, c20); c21 = add(kc, a2, b1, c21);
                c22 = add(kc, a2, b2, c22); c23 = add(kc, a2, b3, c23);
                c30 = add(kc, a3, b0, c30); c31 = add(kc, a3, b1, c31);
                c32 = add(kc, a3, b2, c32); c33 = add(kc, a3, b3, c33);
            }
            kc.localBarrier();
        }
        kc.simdgroupMatrixStore(c00, sums, (down + 0) * 64 + right + 0, 64); kc.simdgroupMatrixStore(c01, sums, (down + 0) * 64 + right + 8, 64);
        kc.simdgroupMatrixStore(c02, sums, (down + 0) * 64 + right + 16, 64); kc.simdgroupMatrixStore(c03, sums, (down + 0) * 64 + right + 24, 64);
        kc.simdgroupMatrixStore(c10, sums, (down + 8) * 64 + right + 0, 64); kc.simdgroupMatrixStore(c11, sums, (down + 8) * 64 + right + 8, 64);
        kc.simdgroupMatrixStore(c12, sums, (down + 8) * 64 + right + 16, 64); kc.simdgroupMatrixStore(c13, sums, (down + 8) * 64 + right + 24, 64);
        kc.simdgroupMatrixStore(c20, sums, (down + 16) * 64 + right + 0, 64); kc.simdgroupMatrixStore(c21, sums, (down + 16) * 64 + right + 8, 64);
        kc.simdgroupMatrixStore(c22, sums, (down + 16) * 64 + right + 16, 64); kc.simdgroupMatrixStore(c23, sums, (down + 16) * 64 + right + 24, 64);
        kc.simdgroupMatrixStore(c30, sums, (down + 24) * 64 + right + 0, 64); kc.simdgroupMatrixStore(c31, sums, (down + 24) * 64 + right + 8, 64);
        kc.simdgroupMatrixStore(c32, sums, (down + 24) * 64 + right + 16, 64); kc.simdgroupMatrixStore(c33, sums, (down + 24) * 64 + right + 24, 64);
        kc.localBarrier();
        for (int i = thread; i < 64 * 64; i += THREADS) {
            float v = sums[i] + bias.get(col + i % 64);
            if (gelu == 1) {
                v = gelu(v);
            }
            y.set((row + i / 64) * cols + col + i % 64, new HalfFloat(v));
        }
    }

    /** x times the share of a normal distribution that lies below x, after formula 7.1.26 of Abramowitz and Stegun, which is off by at most 0.00000015. */
    private static float gelu(float x) {
        float z = TornadoMath.abs(x) * 0.70710678f;
        float t = 1.0f / (1.0f + 0.3275911f * z);
        float above = 0.5f * t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) * TornadoMath.exp(-z * z);
        return x < 0 ? x * above : x * (1.0f - above);
    }

    /** Unpacks a weight of 4 bits (Q4_K) into a table with so many columns, beginning at one of its numbers. */
    static void unpack(Emitter e, ByteArray packed, HalfFloatArray y, int total, int width, int cols, int first) {
        int runs = total / 32;
        e.task(Emitter.grid1D(runs), (g, id) -> g.task(id, Metal::unpacked, e.context(), packed, y, runs, width, cols, first));
    }

    /** Unpacks a weight of 8 bits (Q8_0). */
    static void unpackBytes(Emitter e, ByteArray packed, HalfFloatArray y, int total) {
        int runs = total / 32;
        e.task(Emitter.grid1D(runs), (g, id) -> g.task(id, Metal::unpackedBytes, e.context(), packed, y, runs));
    }

    /** 32 weights of 8 bits after the scale that they share. */
    static void unpackedBytes(KernelContext kc, ByteArray packed, HalfFloatArray y, int runs) {
        int run = kc.globalIdx;
        if (run < runs) {
            int block = run * 34;
            float scale = number(packed.get(block) & 0xff, packed.get(block + 1) & 0xff);
            for (int i = 0; i < 32; i++) {
                y.set(run * 32 + i, new HalfFloat(scale * packed.get(block + 2 + i)));
            }
        }
    }

    /**
     * 32 weights with one scale and one offset. A block has 256: two numbers, the scales and offsets of 6 bits that multiply them, and 4 bits for each weight. Rows of
     * {@code width} weights go into a table with {@code cols} columns.
     */
    static void unpacked(KernelContext kc, ByteArray packed, HalfFloatArray y, int runs, int width, int cols, int first) {
        int run = kc.globalIdx;
        if (run < runs) {
            int to = first + run * 32 / width * cols + run * 32 % width;
            int block = run / 8 * 144;
            int j = run % 8;
            int low = packed.get(block + 4 + j % 4) & 0xff;
            int high = packed.get(block + 8 + j % 4) & 0xff;
            int rest = packed.get(block + 12 + j % 4) & 0xff;
            int scale = j < 4 ? low & 63 : rest & 15 | low >> 6 << 4;
            int offset = j < 4 ? high & 63 : rest >> 4 | high >> 6 << 4;
            float step = scale * number(packed.get(block) & 0xff, packed.get(block + 1) & 0xff);
            float least = offset * number(packed.get(block + 2) & 0xff, packed.get(block + 3) & 0xff);
            int from = block + 16 + j / 2 * 32;
            int shift = j % 2 * 4;
            for (int i = 0; i < 32; i++) {
                y.set(to + i, new HalfFloat(step * ((packed.get(from + i) & 0xff) >> shift & 15) - least));
            }
        }
    }

    /** The number whose 16 bits are in two bytes. */
    private static float number(int low, int high) {
        int exponent = high >> 2 & 31;
        float digits = (high & 3) << 8 | low;
        float size = exponent == 0 ? digits / 16777216.0f : (digits + 1024.0f) * TornadoMath.pow(2.0f, exponent - 25.0f);
        return high > 127 ? -size : size;
    }

    /** The question (part 0), key (1) or value (2) of one word and head, for a simdgroup: the first two are normalised and turned, then all are put as in {@link #byHead}. */
    static void normedByHead(KernelContext kc, FloatArray x, FloatArray scale, FloatArray cos, FloatArray sin, HalfFloatArray y, int words, int padded, int heads, int width, int part) {
        int vector = kc.groupIdx;
        int word = vector % padded;
        int head = vector / padded;
        int c = kc.localIdx * 4;
        float a = 0.0f;
        float b = 0.0f;
        float d = 0.0f;
        float f = 0.0f;
        if (word < words) {
            int at = word * width + (part * heads + head) * 128 + c;
            a = x.get(at);
            b = x.get(at + 1);
            d = x.get(at + 2);
            f = x.get(at + 3);
        }
        if (part < 2) {
            float size = 1.0f / TornadoMath.sqrt(kc.simdSum(a * a + b * b + d * d + f * f) / 128.0f + 1e-6f);
            int angle = TornadoMath.min(word, words - 1) * 64 + c / 2;
            float a1 = a * size * scale.get(c);
            float b1 = b * size * scale.get(c + 1);
            float d1 = d * size * scale.get(c + 2);
            float f1 = f * size * scale.get(c + 3);
            a = a1 * cos.get(angle) - b1 * sin.get(angle);
            b = a1 * sin.get(angle) + b1 * cos.get(angle);
            d = d1 * cos.get(angle + 1) - f1 * sin.get(angle + 1);
            f = d1 * sin.get(angle + 1) + f1 * cos.get(angle + 1);
        }
        int to = vector * 128 + c;
        y.set(to, new HalfFloat(a));
        y.set(to + 1, new HalfFloat(b));
        y.set(to + 2, new HalfFloat(d));
        y.set(to + 3, new HalfFloat(f));
    }

    static void beside(KernelContext kc, FloatArray a, FloatArray x, HalfFloatArray y, int total, int width, int seen, int wide) {
        int i = kc.globalIdx;
        if (i < total) {
            int word = i / width;
            int c = i % width;
            float v;
            if (c < seen) {
                v = a.get(word * seen + c);
            } else {
                int at = word * wide + 2 * seen + c;
                float g = x.get(at);
                v = g / (1.0f + TornadoMath.exp(-g)) * x.get(at + width - seen);
            }
            y.set(i, new HalfFloat(v));
        }
    }

    /** [1, words, heads, 128] to [heads, padded, 128], with zeros after the last word. Neighbouring pairs of numbers are turned by the angles of the word. */
    static void byHead(KernelContext kc, FloatArray x, FloatArray cos, FloatArray sin, HalfFloatArray y, int numbers, int words, int padded, int heads, int turn) {
        int i = kc.globalIdx;
        if (i < numbers) {
            int word = i / 128 % padded;
            int head = i / (128 * padded);
            int c = i % 128;
            float value = 0.0f;
            if (word < words) {
                int at = (word * heads + head) * 128 + c;
                value = x.get(at);
                if (turn > 0) {
                    int angle = word * 64 + (turn == 1 ? c / 2 : c % 64);
                    value = c / turn % 2 == 0 ? value * cos.get(angle) - x.get(at + turn) * sin.get(angle) : x.get(at - turn) * sin.get(angle) + value * cos.get(angle);
                }
            }
            y.set(i, new HalfFloat(value));
        }
    }

    /** Questions (part 0), keys (1) or values (2) [1, words, 3 * heads * 128] to [heads, padded, 128], with zeros after the last word. */
    static void partByHead(KernelContext kc, HalfFloatArray x, HalfFloatArray y, int numbers, int words, int padded, int heads, int part) {
        int i = kc.globalIdx;
        if (i < numbers) {
            int word = i / 128 % padded;
            int head = i / (128 * padded);
            float value = 0.0f;
            if (word < words) {
                value = x.get((word * 3 * heads + part * heads + head) * 128 + i % 128).getFloat32();
            }
            y.set(i, new HalfFloat(value));
        }
    }

    /** The SiLU of the first half of each row, times the second half. */
    static void gated(KernelContext kc, FloatArray x, FloatArray y, int total, int width) {
        int i = kc.globalIdx;
        if (i < total) {
            int at = i / width * 2 * width + i % width;
            float v = x.get(at);
            y.set(i, v / (1.0f + TornadoMath.exp(-v)) * x.get(at + width));
        }
    }

    /**
     * 64 words of one head, 8 for each simdgroup; they look at 32 words at a time. The softmax does not look for the largest score first, as others
     * do: questions and keys come out of a norm, whose scales in FLUX.2 and MOSS-Image keep every score between -68 and 68, and e^68 times the number of
     * words still fits into 32 bits. In FLUX.3 they may be larger: with {@code careful} at 1, all shares are taken from the largest score so far, and what was
     * added up before becomes smaller when a larger one comes.
     */
    static void attention(KernelContext kc, HalfFloatArray q, HalfFloatArray k, HalfFloatArray v, FloatArray y, int words, int padded, int heads, int careful) {
        HalfFloat[] keys = kc.allocateHalfFloatLocalArray(32 * 128);
        HalfFloat[] values = kc.allocateHalfFloatLocalArray(32 * 128);
        float[] shares = kc.allocateFloatLocalArray(64 * 32);
        float[] most = kc.allocateFloatLocalArray(8 * 64);
        int thread = kc.localIdx;
        int lane = thread % 32;
        int mine = thread / 32 * 8 * 32;
        int ours = thread / 32 * 64;
        int head = kc.groupIdx % heads;
        int row = TornadoMath.min(kc.groupIdx / heads * 64 + thread / 32 * 8, words - 8);
        int from = head * padded * 128;
        int at = from + row * 128;
        // the largest score of each row so far
        float least = careful == 1 ? NEVER : 0.0f;
        float m0 = least; float m1 = least; float m2 = least; float m3 = least;
        float m4 = least; float m5 = least; float m6 = least; float m7 = least;
        // what this thread has seen of the total of each row
        float t0 = 0.0f; float t1 = 0.0f; float t2 = 0.0f; float t3 = 0.0f;
        float t4 = 0.0f; float t5 = 0.0f; float t6 = 0.0f; float t7 = 0.0f;
        Matrix8x8Half q0 = kc.simdgroupMatrixLoad(q, at + 0, 128); Matrix8x8Half q1 = kc.simdgroupMatrixLoad(q, at + 8, 128);
        Matrix8x8Half q2 = kc.simdgroupMatrixLoad(q, at + 16, 128); Matrix8x8Half q3 = kc.simdgroupMatrixLoad(q, at + 24, 128);
        Matrix8x8Half q4 = kc.simdgroupMatrixLoad(q, at + 32, 128); Matrix8x8Half q5 = kc.simdgroupMatrixLoad(q, at + 40, 128);
        Matrix8x8Half q6 = kc.simdgroupMatrixLoad(q, at + 48, 128); Matrix8x8Half q7 = kc.simdgroupMatrixLoad(q, at + 56, 128);
        Matrix8x8Half q8 = kc.simdgroupMatrixLoad(q, at + 64, 128); Matrix8x8Half q9 = kc.simdgroupMatrixLoad(q, at + 72, 128);
        Matrix8x8Half q10 = kc.simdgroupMatrixLoad(q, at + 80, 128); Matrix8x8Half q11 = kc.simdgroupMatrixLoad(q, at + 88, 128);
        Matrix8x8Half q12 = kc.simdgroupMatrixLoad(q, at + 96, 128); Matrix8x8Half q13 = kc.simdgroupMatrixLoad(q, at + 104, 128);
        Matrix8x8Half q14 = kc.simdgroupMatrixLoad(q, at + 112, 128); Matrix8x8Half q15 = kc.simdgroupMatrixLoad(q, at + 120, 128);
        Matrix8x8Float o0 = kc.simdgroupMatrixZero(); Matrix8x8Float o1 = kc.simdgroupMatrixZero();
        Matrix8x8Float o2 = kc.simdgroupMatrixZero(); Matrix8x8Float o3 = kc.simdgroupMatrixZero();
        Matrix8x8Float o4 = kc.simdgroupMatrixZero(); Matrix8x8Float o5 = kc.simdgroupMatrixZero();
        Matrix8x8Float o6 = kc.simdgroupMatrixZero(); Matrix8x8Float o7 = kc.simdgroupMatrixZero();
        Matrix8x8Float o8 = kc.simdgroupMatrixZero(); Matrix8x8Float o9 = kc.simdgroupMatrixZero();
        Matrix8x8Float o10 = kc.simdgroupMatrixZero(); Matrix8x8Float o11 = kc.simdgroupMatrixZero();
        Matrix8x8Float o12 = kc.simdgroupMatrixZero(); Matrix8x8Float o13 = kc.simdgroupMatrixZero();
        Matrix8x8Float o14 = kc.simdgroupMatrixZero(); Matrix8x8Float o15 = kc.simdgroupMatrixZero();
        for (int key = 0; key < padded; key += 32) {
            int there = from + key * 128;
            for (int j = thread * 8; j < 32 * 128; j += LOOKING * 8) {
                for (int i = 0; i < 8; i++) {
                    keys[j + i] = k.get(there + j + i);
                }
            }
            for (int j = thread * 8; j < 32 * 128; j += LOOKING * 8) {
                for (int i = 0; i < 8; i++) {
                    values[j + i] = v.get(there + j + i);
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
            if (careful == 1) {
                // each thread looks at 8 scores of one row
                float largest = NEVER;
                for (int i = 0; i < 8; i++) {
                    if (key + lane / 8 * 8 + i < words) {
                        largest = TornadoMath.max(largest, shares[mine + lane % 8 * 32 + lane / 8 * 8 + i] * SCALE);
                    }
                }
                most[ours + lane] = largest;
                kc.localBarrier();
                float n0 = TornadoMath.max(m0, largest(most, ours + 0));
                float n1 = TornadoMath.max(m1, largest(most, ours + 1));
                float n2 = TornadoMath.max(m2, largest(most, ours + 2));
                float n3 = TornadoMath.max(m3, largest(most, ours + 3));
                float n4 = TornadoMath.max(m4, largest(most, ours + 4));
                float n5 = TornadoMath.max(m5, largest(most, ours + 5));
                float n6 = TornadoMath.max(m6, largest(most, ours + 6));
                float n7 = TornadoMath.max(m7, largest(most, ours + 7));
                float rise = n0 - m0 + n1 - m1 + n2 - m2 + n3 - m3 + n4 - m4 + n5 - m5 + n6 - m6 + n7 - m7;
                kc.localBarrier();
                float f0 = TornadoMath.exp(m0 - n0);
                float f1 = TornadoMath.exp(m1 - n1);
                float f2 = TornadoMath.exp(m2 - n2);
                float f3 = TornadoMath.exp(m3 - n3);
                float f4 = TornadoMath.exp(m4 - n4);
                float f5 = TornadoMath.exp(m5 - n5);
                float f6 = TornadoMath.exp(m6 - n6);
                float f7 = TornadoMath.exp(m7 - n7);
                // a matrix with these on its diagonal
                int on0 = lane / 8;
                int on1 = lane % 8;
                float less = on0 == 0 ? f0 : on0 == 1 ? f1 : on0 == 2 ? f2 : f3;
                float lower = on0 == 0 ? f4 : on0 == 1 ? f5 : on0 == 2 ? f6 : f7;
                most[ours + lane] = on0 == on1 ? less : 0.0f;
                most[ours + 32 + lane] = on0 + 4 == on1 ? lower : 0.0f;
                kc.localBarrier();
                m0 = n0; t0 *= f0;
                m1 = n1; t1 *= f1;
                m2 = n2; t2 *= f2;
                m3 = n3; t3 *= f3;
                m4 = n4; t4 *= f4;
                m5 = n5; t5 *= f5;
                m6 = n6; t6 *= f6;
                m7 = n7; t7 *= f7;
                if (rise > 0.0f) {
                    Matrix8x8Float smaller = kc.simdgroupMatrixLoad(most, ours, 8);
                    Matrix8x8Float none = kc.simdgroupMatrixZero();
                    o0 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o0, none);
                    o1 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o1, none);
                    o2 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o2, none);
                    o3 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o3, none);
                    o4 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o4, none);
                    o5 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o5, none);
                    o6 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o6, none);
                    o7 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o7, none);
                    o8 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o8, none);
                    o9 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o9, none);
                    o10 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o10, none);
                    o11 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o11, none);
                    o12 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o12, none);
                    o13 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o13, none);
                    o14 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o14, none);
                    o15 = kc.simdgroupMatrixMultiplyAccumulate(smaller, o15, none);
                }
            }
            float on = key + lane < words ? 1.0f : 0.0f;
            float e0 = on * TornadoMath.exp(shares[mine + 0 + lane] * SCALE - m0);
            float e1 = on * TornadoMath.exp(shares[mine + 32 + lane] * SCALE - m1);
            float e2 = on * TornadoMath.exp(shares[mine + 64 + lane] * SCALE - m2);
            float e3 = on * TornadoMath.exp(shares[mine + 96 + lane] * SCALE - m3);
            float e4 = on * TornadoMath.exp(shares[mine + 128 + lane] * SCALE - m4);
            float e5 = on * TornadoMath.exp(shares[mine + 160 + lane] * SCALE - m5);
            float e6 = on * TornadoMath.exp(shares[mine + 192 + lane] * SCALE - m6);
            float e7 = on * TornadoMath.exp(shares[mine + 224 + lane] * SCALE - m7);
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
        int to = (row * heads + head) * 128;
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o0, zero), y, to + 0, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o1, zero), y, to + 8, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o2, zero), y, to + 16, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o3, zero), y, to + 24, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o4, zero), y, to + 32, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o5, zero), y, to + 40, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o6, zero), y, to + 48, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o7, zero), y, to + 56, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o8, zero), y, to + 64, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o9, zero), y, to + 72, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o10, zero), y, to + 80, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o11, zero), y, to + 88, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o12, zero), y, to + 96, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o13, zero), y, to + 104, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o14, zero), y, to + 112, heads * 128);
        kc.simdgroupMatrixStore(kc.simdgroupMatrixMultiplyAccumulate(whole, o15, zero), y, to + 120, heads * 128);
    }

    /** The largest score of a row, out of four parts. */
    private static float largest(float[] most, int at) {
        return TornadoMath.max(TornadoMath.max(most[at], most[at + 8]), TornadoMath.max(most[at + 16], most[at + 24]));
    }

    /** Mean and variance of each line of each group of channels. */
    static void lineStatistics(KernelContext kc, HalfFloatArray x, FloatArray out, int groups, int rows, int cols, int channels) {
        int line = kc.globalIdx;
        if (line < groups * rows) {
            int each = channels / groups;
            int first = line % rows * cols * channels + line / rows * each;
            float sum = 0;
            for (int col = 0; col < cols; col++) {
                for (int c = 0; c < each; c++) {
                    sum += x.get(first + col * channels + c).getFloat32();
                }
            }
            float mean = sum / (cols * each);
            float squares = 0;
            for (int col = 0; col < cols; col++) {
                for (int c = 0; c < each; c++) {
                    float d = x.get(first + col * channels + c).getFloat32() - mean;
                    squares += d * d;
                }
            }
            out.set(2 * line, mean);
            out.set(2 * line + 1, squares / (cols * each));
        }
    }

    static void norm(KernelContext kc, HalfFloatArray x, FloatArray groups, FloatArray weight, FloatArray bias, HalfFloatArray y, int total, int rows, int cols, int channels, int border, int silu) {
        int i = kc.globalIdx;
        if (i < total) {
            int channel = i % channels;
            int col = i / channels % (cols + 2 * border) - border;
            int row = i / channels / (cols + 2 * border) - border;
            float v = 0.0f;
            if (row >= 0 & row < rows & col >= 0 & col < cols) {
                int group = channel / (channels / 32);
                v = (x.get((row * cols + col) * channels + channel).getFloat32() - groups.get(2 * group)) * groups.get(2 * group + 1) * weight.get(channel) + bias.get(channel);
                if (silu == 1) {
                    v = v / (1.0f + TornadoMath.exp(-v));
                }
            }
            y.set(i, new HalfFloat(v));
        }
    }

    static void enlarge(KernelContext kc, HalfFloatArray x, HalfFloatArray y, int total, int rows, int cols, int channels, int times, int before) {
        int i = kc.globalIdx;
        if (i < total) {
            int channel = i % channels;
            int wide = cols * times + 1 + before;
            int col = i / channels % wide - before;
            int row = i / channels / wide - before;
            float v = 0.0f;
            if (row >= 0 & row < rows * times & col >= 0 & col < cols * times) {
                v = x.get((row / times * cols + col / times) * channels + channel).getFloat32();
            }
            y.set(i, new HalfFloat(v));
        }
    }

    /** Eight runs of 8 points beside each other, and 64 channels: a product for each place that the weight looks at. */
    static void convolution(KernelContext kc, HalfFloatArray x, HalfFloatArray weight, FloatArray bias, HalfFloatArray y, int rows, int cols, int wide, int channelPieces, int inPieces,
            int out, int size, int stride) {
        int channels = channelPieces * PIECE;
        int in = inPieces * PIECE;
        HalfFloat[] a = kc.allocateHalfFloatLocalArray(64 * 16);
        HalfFloat[] b = kc.allocateHalfFloatLocalArray(64 * 16);
        float[] sums = kc.allocateFloatLocalArray(64 * 64);
        int thread = kc.localIdx;
        int down = thread / 64 * 32;
        int right = thread / 32 % 2 * 32;
        int across = out / 64;
        int first = kc.groupIdx / across * 8;
        int channel = kc.groupIdx % across * 64;
        int inRow = (cols + 7) / 8;
        int runs = rows * inRow;
        int fromX = (start(TornadoMath.min(first + thread / 16, runs - 1), inRow, cols, wide) + thread / 2 % 8) * stride * channels + thread % 2 * 8;
        int fromWeight = (channel + thread / 2) * size * size * in + thread % 2 * 8;
        Matrix8x8Float c00 = kc.simdgroupMatrixZero(); Matrix8x8Float c01 = kc.simdgroupMatrixZero();
        Matrix8x8Float c02 = kc.simdgroupMatrixZero(); Matrix8x8Float c03 = kc.simdgroupMatrixZero();
        Matrix8x8Float c10 = kc.simdgroupMatrixZero(); Matrix8x8Float c11 = kc.simdgroupMatrixZero();
        Matrix8x8Float c12 = kc.simdgroupMatrixZero(); Matrix8x8Float c13 = kc.simdgroupMatrixZero();
        Matrix8x8Float c20 = kc.simdgroupMatrixZero(); Matrix8x8Float c21 = kc.simdgroupMatrixZero();
        Matrix8x8Float c22 = kc.simdgroupMatrixZero(); Matrix8x8Float c23 = kc.simdgroupMatrixZero();
        Matrix8x8Float c30 = kc.simdgroupMatrixZero(); Matrix8x8Float c31 = kc.simdgroupMatrixZero();
        Matrix8x8Float c32 = kc.simdgroupMatrixZero(); Matrix8x8Float c33 = kc.simdgroupMatrixZero();
        for (int p = 0; p < size * size * in; p += 16) {
            int place = p / in;
            int there = fromX + (place / size * wide + place % size) * channels + p % in;
            for (int i = 0; i < 8; i++) {
                a[thread * 8 + i] = x.get(there + i);
            }
            for (int i = 0; i < 8; i++) {
                b[thread * 8 + i] = weight.get(fromWeight + p + i);
            }
            kc.localBarrier();
            for (int q = 0; q < 16; q += 8) {
                Matrix8x8Half a0 = kc.simdgroupMatrixLoad(a, (down + 0) * 16 + q, 16);
                Matrix8x8Half a1 = kc.simdgroupMatrixLoad(a, (down + 8) * 16 + q, 16);
                Matrix8x8Half a2 = kc.simdgroupMatrixLoad(a, (down + 16) * 16 + q, 16);
                Matrix8x8Half a3 = kc.simdgroupMatrixLoad(a, (down + 24) * 16 + q, 16);
                Matrix8x8Half b0 = kc.simdgroupMatrixLoadTransposed(b, (right + 0) * 16 + q, 16);
                Matrix8x8Half b1 = kc.simdgroupMatrixLoadTransposed(b, (right + 8) * 16 + q, 16);
                Matrix8x8Half b2 = kc.simdgroupMatrixLoadTransposed(b, (right + 16) * 16 + q, 16);
                Matrix8x8Half b3 = kc.simdgroupMatrixLoadTransposed(b, (right + 24) * 16 + q, 16);
                c00 = add(kc, a0, b0, c00); c01 = add(kc, a0, b1, c01);
                c02 = add(kc, a0, b2, c02); c03 = add(kc, a0, b3, c03);
                c10 = add(kc, a1, b0, c10); c11 = add(kc, a1, b1, c11);
                c12 = add(kc, a1, b2, c12); c13 = add(kc, a1, b3, c13);
                c20 = add(kc, a2, b0, c20); c21 = add(kc, a2, b1, c21);
                c22 = add(kc, a2, b2, c22); c23 = add(kc, a2, b3, c23);
                c30 = add(kc, a3, b0, c30); c31 = add(kc, a3, b1, c31);
                c32 = add(kc, a3, b2, c32); c33 = add(kc, a3, b3, c33);
            }
            kc.localBarrier();
        }
        kc.simdgroupMatrixStore(c00, sums, (down + 0) * 64 + right + 0, 64); kc.simdgroupMatrixStore(c01, sums, (down + 0) * 64 + right + 8, 64);
        kc.simdgroupMatrixStore(c02, sums, (down + 0) * 64 + right + 16, 64); kc.simdgroupMatrixStore(c03, sums, (down + 0) * 64 + right + 24, 64);
        kc.simdgroupMatrixStore(c10, sums, (down + 8) * 64 + right + 0, 64); kc.simdgroupMatrixStore(c11, sums, (down + 8) * 64 + right + 8, 64);
        kc.simdgroupMatrixStore(c12, sums, (down + 8) * 64 + right + 16, 64); kc.simdgroupMatrixStore(c13, sums, (down + 8) * 64 + right + 24, 64);
        kc.simdgroupMatrixStore(c20, sums, (down + 16) * 64 + right + 0, 64); kc.simdgroupMatrixStore(c21, sums, (down + 16) * 64 + right + 8, 64);
        kc.simdgroupMatrixStore(c22, sums, (down + 16) * 64 + right + 16, 64); kc.simdgroupMatrixStore(c23, sums, (down + 16) * 64 + right + 24, 64);
        kc.simdgroupMatrixStore(c30, sums, (down + 24) * 64 + right + 0, 64); kc.simdgroupMatrixStore(c31, sums, (down + 24) * 64 + right + 8, 64);
        kc.simdgroupMatrixStore(c32, sums, (down + 24) * 64 + right + 16, 64); kc.simdgroupMatrixStore(c33, sums, (down + 24) * 64 + right + 24, 64);
        kc.localBarrier();
        for (int i = thread; i < 64 * 64; i += 128) {
            int point = start(TornadoMath.min(first + i / 512, runs - 1), inRow, cols, cols) + i / 64 % 8;
            y.set(point * out + channel + i % 64, new HalfFloat(sums[i] + bias.get(channel + i % 64)));
        }
    }

    /** Where a run of 8 points starts in a picture whose lines are {@code wide} points apart; the last run of a line moves back to fit. */
    private static int start(int run, int inRow, int cols, int wide) {
        return run / inRow * wide + TornadoMath.min(run % inRow * 8, cols - 8);
    }
}

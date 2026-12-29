package darkroom;

import java.util.Map;

import ai.beestream.jitnn.CustomOp;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import ai.beestream.jitnn.kernels.GgufKernels;
import ai.beestream.jitnn.natives.Libs;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * A layer of {@link Flux3Painter}: what comes before attention, and what comes after it and beside it. All layers write what they need in between into the
 * same few tables of 16 bits. Weights that are used together are unpacked into one table, so that a layer takes three products instead of six.
 */
final class Flux3Layer {

    private static final int WIDTH = 3072;
    private static final int HEADS = 24;
    /** The gated numbers of a row. */
    private static final int INNER = 3 * WIDTH;

    /** What a row thinks reaches 240,000, and 16 bits end at 65,504. So it is this much smaller until it is added to x. */
    private static final float SMALLER = 32;

    private Flux3Layer() {
    }

    /** The files have two packings: the first is that of most weights, the other that of the values and the last product in some layers. */
    private static final Map<DType, CustomOp> ASK = Map.of(DType.Q4_K, ask(DType.Q4_K), DType.Q6_K, ask(DType.Q6_K));
    private static final Map<DType, CustomOp> ANSWER = Map.of(DType.Q4_K, answer(DType.Q4_K), DType.Q6_K, answer(DType.Q6_K));

    /**
     * Questions, keys and values of each row, side by side. Inputs: x, what moves it (see {@link Kernels#moved}), the three weights, the scales of questions
     * and keys, cosine and sine. Attributes: where the second and the third part begin.
     */
    private static CustomOp ask(DType values) {
        return CustomOp.builder("darkroomAsk" + values).inputs(DType.F32, DType.F16, DType.Q4_K, DType.Q4_K, values, DType.F32, DType.F32, DType.F32, DType.F32)
                .output((in, a) -> Shape.of(1, in[0].dim(1), 3 * WIDTH), DType.F16).launch((e, n) -> {
                    int rows = n.in(0).dim(1);
                    FloatArray scaleQ = e.f32(n.in(5));
                    FloatArray scaleK = e.f32(n.in(6));
                    FloatArray cos = e.f32(n.in(7));
                    FloatArray sin = e.f32(n.in(8));
                    HalfFloatArray y = e.f16(n.out(0));
                    HalfFloatArray x = e.sharedScratchF16("darkroomIn", rows * WIDTH);
                    HalfFloatArray weight = weight(e);
                    Kernels.moved(e, e.f32(n.in(0)), e.f16(n.in(1)), x, rows, WIDTH, 0, 0, n.iattr[0], n.iattr[1], 1e-6f);
                    for (int i = 0; i < 3; i++) {
                        unpack(e, n.in(2 + i), weight, WIDTH, i * WIDTH * WIDTH);
                    }
                    product(e, x, weight, y, rows, 3 * WIDTH, WIDTH);
                    e.task(Emitter.blocks1D(2 * rows * HEADS, 64), (g, id) -> g.task(id, EnlargerLayer::turn, e.context(), y, scaleQ, scaleK, cos, sin, rows, HEADS));
                }).build();
    }

    /**
     * What the heads saw and what each row thinks for itself, added to x. Inputs: x, what moves it, what the heads saw, its weight, and the two weights of the
     * thinking. Attributes: where the second and the third part begin.
     */
    private static CustomOp answer(DType last) {
        return CustomOp.builder("darkroomAnswer" + last).inputs(DType.F32, DType.F16, DType.F16, DType.Q4_K, DType.Q4_K, last).output((in, a) -> in[0].shape(), DType.F32).launch((e, n) -> {
            int second = n.iattr[0];
            int third = n.iattr[1];
            int rows = n.in(0).dim(1);
            int both = WIDTH + INNER;
            int numbers = rows * both;
            int total = rows * WIDTH;
            FloatArray x = e.f32(n.in(0));
            HalfFloatArray by = e.f16(n.in(1));
            HalfFloatArray seen = e.f16(n.in(2));
            FloatArray y = e.f32(n.out(0));
            HalfFloatArray moved = e.sharedScratchF16("darkroomIn", rows * WIDTH);
            HalfFloatArray wide = e.sharedScratchF16("darkroomWide", rows * 2 * INNER);
            HalfFloatArray beside = e.sharedScratchF16("darkroomBeside", numbers);
            HalfFloatArray weight = weight(e);
            Kernels.moved(e, x, by, moved, rows, WIDTH, 0, 0, second, third, 1e-6f);
            unpack(e, n.in(4), weight, WIDTH, 0);
            product(e, moved, weight, wide, rows, 2 * INNER, WIDTH);
            e.task(Emitter.grid1D(numbers), (g, id) -> g.task(id, Flux3Layer::beside, e.context(), seen, wide, beside, numbers, WIDTH, INNER, 1 / SMALLER));
            unpack(e, n.in(3), weight, both, 0);
            unpack(e, n.in(5), weight, both, WIDTH);
            product(e, beside, weight, moved, rows, WIDTH, both);
            e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Flux3Layer::add, e.context(), x, moved, by, y, total, WIDTH, second, third, SMALLER));
        }).build();
    }

    static Tensor ask(Tensor x, Tensor by, Tensor q, Tensor k, Tensor v, Tensor scaleQ, Tensor scaleK, Tensor cos, Tensor sin, int second, int third) {
        return ASK.get(v.dtype()).apply(new int[] {second, third}, new float[0], x, by, q, k, v, scaleQ, scaleK, cos, sin);
    }

    static Tensor answer(Tensor x, Tensor by, Tensor seen, Tensor out, Tensor wide, Tensor last, int second, int third) {
        return ANSWER.get(last.dtype()).apply(new int[] {second, third}, new float[0], x, by, seen, out, wide, last);
    }

    private static HalfFloatArray weight(Emitter e) {
        return e.sharedScratchF16("darkroomWeight", 2 * INNER * WIDTH);
    }

    /** Unpacks a weight into a table with so many columns, beginning at one of its numbers. */
    private static void unpack(Emitter e, Tensor weight, HalfFloatArray y, int cols, int from) {
        int total = weight.numel();
        int width = weight.dim(1);
        ByteArray packed = e.blocks(weight);
        if (weight.dtype() == DType.Q6_K) {
            e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Flux3Layer::unpackedQ6, e.context(), packed, y, total, width, cols, from));
        } else {
            e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Flux3Layer::unpackedQ4, e.context(), packed, y, total, width, cols, from));
        }
    }

    private static void product(Emitter e, HalfFloatArray x, HalfFloatArray weight, HalfFloatArray y, int rows, int out, int in) {
        if (!Libs.gemmHalfOut(e, x, weight, y, null, rows, out, in, 0, 1, 0)) {
            throw new IllegalStateException("no 16-bit product: cuBLAS is missing");
        }
    }

    static void unpackedQ4(KernelContext kc, ByteArray packed, HalfFloatArray y, int total, int width, int cols, int from) {
        int i = Kernels.one(kc, total);
        y.set(from + i / width * cols + i % width, new HalfFloat(GgufKernels.q4_k(packed, i)));
    }

    static void unpackedQ6(KernelContext kc, ByteArray packed, HalfFloatArray y, int total, int width, int cols, int from) {
        int i = Kernels.one(kc, total);
        y.set(from + i / width * cols + i % width, new HalfFloat(GgufKernels.q6_k(packed, i)));
    }

    /** What the heads saw, and beside it the gated numbers. */
    static void beside(KernelContext kc, HalfFloatArray seen, HalfFloatArray wide, HalfFloatArray y, int total, int width, int inner, float times) {
        int i = Kernels.one(kc, total);
        int row = i / (width + inner);
        int col = i % (width + inner);
        if (col < width) {
            y.set(i, new HalfFloat(seen.get(row * width + col).getFloat32() * times));
        } else {
            int at = row * 2 * inner + col - width;
            float v = wide.get(at).getFloat32();
            y.set(i, new HalfFloat(v / (1.0f + TornadoMath.exp(-v)) * wide.get(at + inner).getFloat32() * times));
        }
    }

    /** Through the gate of each part. */
    static void add(KernelContext kc, FloatArray x, HalfFloatArray more, HalfFloatArray by, FloatArray y, int total, int width, int second, int third, float times) {
        int i = Kernels.one(kc, total);
        int row = i / width;
        int part = row < second ? 0 : row < third ? 1 : 2;
        y.set(i, x.get(i) + more.get(i).getFloat32() * times * by.get((3 * part + 2) * width + i % width).getFloat32());
    }
}

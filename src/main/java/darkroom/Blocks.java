package darkroom;

import ai.beestream.jitnn.Autocast;
import ai.beestream.jitnn.CustomOp;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import ai.beestream.jitnn.kernels.GemmKernels;
import ai.beestream.jitnn.natives.Libs;
import ai.beestream.jitnn.ops.FlashAttention;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * What the layers of {@link Sight}, {@link Sculptor} and {@link Caster} are made of. A table x [1, rows, width] keeps 32 bits from layer to layer. What is
 * worked out in between has 16 bits, for the tensor cores. {@code by} holds what moves x: for each half of a layer {@code width} numbers to add after the
 * norm, as many to multiply with before that, and as many for the gate through which the result goes back to x. Needs an NVIDIA GPU.
 */
final class Blocks {

    /** Numbers of a head. */
    static final int HEAD = 64;
    private static final int PAIRS = HEAD / 2;

    private Blocks() {
    }

    /** Questions, keys and values side by side, not turned. Inputs: x, by, the weight, the bias, and the scales of questions and keys. */
    private static final CustomOp ASK = CustomOp.builder("darkroomAskPlain").inputs(DType.F32, DType.F32, DType.F16, DType.F32, DType.F32, DType.F32)
            .output((in, a) -> Shape.of(1, in[0].dim(1), in[2].dim(0)), DType.F16).launch((e, n) -> {
                HalfFloatArray y = e.f16(n.out(0));
                asked(e, n.in(0), n.in(1), n.in(2), n.in(3), y, n.fattr[0], 0);
                int rows = n.in(0).dim(1);
                int heads = n.in(2).dim(0) / 3 / HEAD;
                int all = 2 * rows * heads;
                FloatArray scaleQ = e.f32(n.in(4));
                FloatArray scaleK = e.f32(n.in(5));
                e.task(Emitter.blocks1D(all, PAIRS), (g, id) -> g.task(id, Blocks::measured, e.context(), y, scaleQ, scaleK, all, heads));
            }).build();

    /** The same, turned by angles that each row has worked out for itself. Inputs: also those, [1, rows, 3 * heads], and the waves of a head. */
    private static final CustomOp ASK_TURNED = CustomOp.builder("darkroomAskTurned").inputs(DType.F32, DType.F32, DType.F16, DType.F32, DType.F32, DType.F32, DType.F32, DType.F32)
            .output((in, a) -> Shape.of(1, in[0].dim(1), in[2].dim(0)), DType.F16).launch((e, n) -> {
                HalfFloatArray y = e.f16(n.out(0));
                asked(e, n.in(0), n.in(1), n.in(2), n.in(3), y, n.fattr[0], 0);
                int rows = n.in(0).dim(1);
                int heads = n.in(2).dim(0) / 3 / HEAD;
                int all = 2 * rows * heads;
                FloatArray scaleQ = e.f32(n.in(4));
                FloatArray scaleK = e.f32(n.in(5));
                FloatArray where = e.f32(n.in(6));
                FloatArray waves = e.f32(n.in(7));
                e.task(Emitter.blocks1D(all, PAIRS), (g, id) -> g.task(id, Blocks::measuredTurned, e.context(), y, scaleQ, scaleK, where, waves, all, heads));
            }).build();

    /** Questions, keys and values, turned by the place of a patch and not measured. Inputs: x, by, the weight, the bias, cosine and sine. Attribute: how many rows before the patches. */
    private static final CustomOp ASK_PLACED = CustomOp.builder("darkroomAskPlaced").inputs(DType.F32, DType.F32, DType.F16, DType.F32, DType.F32, DType.F32)
            .output((in, a) -> Shape.of(1, in[0].dim(1), in[2].dim(0)), DType.F16).launch((e, n) -> {
                HalfFloatArray y = e.f16(n.out(0));
                asked(e, n.in(0), n.in(1), n.in(2), n.in(3), y, n.fattr[0], 0);
                int first = n.iattr[0];
                int heads = n.in(2).dim(0) / 3 / HEAD;
                int all = 2 * (n.in(0).dim(1) - first) * heads * PAIRS;
                FloatArray cos = e.f32(n.in(4));
                FloatArray sin = e.f32(n.in(5));
                e.task(Emitter.grid1D(all), (g, id) -> g.task(id, Blocks::placed, e.context(), y, cos, sin, all, heads, first));
            }).build();

    /** Only the questions, [1, rows, width]. Inputs: x, by, the weight, the bias and the scale. */
    private static final CustomOp QUESTION = CustomOp.builder("darkroomQuestion").inputs(DType.F32, DType.F32, DType.F16, DType.F32, DType.F32)
            .output((in, a) -> Shape.of(1, in[0].dim(1), in[2].dim(0)), DType.F16).launch((e, n) -> {
                HalfFloatArray y = e.f16(n.out(0));
                asked(e, n.in(0), n.in(1), n.in(2), n.in(3), y, n.fattr[0], n.iattr[0]);
                measure(e, y, n.in(4), n.in(0).dim(1), n.in(2).dim(0));
            }).build();

    /** Keys from another table. Inputs: that table, the weight, the bias and the scale. */
    private static final CustomOp KEY = CustomOp.builder("darkroomKey").inputs(DType.F32, DType.F16, DType.F32, DType.F32).output((in, a) -> Shape.of(1, in[0].dim(1), in[1].dim(0)), DType.F16).launch((e, n) -> {
        HalfFloatArray y = e.f16(n.out(0));
        halved(e, n.in(0), n.in(1), n.in(2), y);
        measure(e, y, n.in(3), n.in(0).dim(1), n.in(1).dim(0));
    }).build();

    /** Values from another table. Inputs: that table, the weight and the bias. */
    private static final CustomOp VALUE = CustomOp.builder("darkroomValue").inputs(DType.F32, DType.F16, DType.F32).output((in, a) -> Shape.of(1, in[0].dim(1), in[1].dim(0)), DType.F16)
            .launch((e, n) -> halved(e, n.in(0), n.in(1), n.in(2), e.f16(n.out(0)))).build();

    /** What the heads saw goes back to x. Inputs: x, by, what they saw, the weight and the bias. Attribute: where the numbers in {@code by} begin. */
    private static final CustomOp SEE = CustomOp.builder("darkroomSee").inputs(DType.F32, DType.F32, DType.F16, DType.F16, DType.F32).output((in, a) -> in[0].shape(), DType.F32).launch((e, n) -> {
        int rows = n.in(0).dim(1);
        int width = n.in(0).dim(2);
        HalfFloatArray more = e.sharedScratchF16("darkroomIn", rows * width);
        product(e, e.f16(n.in(2)), n.in(3), more, e.f32(n.in(4)), rows, GemmKernels.BIAS);
        added(e, n.in(0), n.in(1), more, n.out(0), n.iattr[0]);
    }).build();

    /** Every row thinks for itself. Inputs: x, by, and two weights, each with its bias. Attribute: where the numbers in {@code by} begin. */
    private static final CustomOp THINK = CustomOp.builder("darkroomThinkPlain").inputs(DType.F32, DType.F32, DType.F16, DType.F32, DType.F16, DType.F32).output((in, a) -> in[0].shape(), DType.F32).launch((e, n) -> {
        int rows = n.in(0).dim(1);
        HalfFloatArray moved = moved(e, n.in(0), n.in(1), n.fattr[0], n.iattr[0]);
        HalfFloatArray wide = e.sharedScratchF16("darkroomWide", rows * n.in(2).dim(0));
        product(e, moved, n.in(2), wide, e.f32(n.in(3)), rows, GemmKernels.BIAS | GemmKernels.GELU_TANH);
        product(e, wide, n.in(4), moved, e.f32(n.in(5)), rows, GemmKernels.BIAS);
        added(e, n.in(0), n.in(1), moved, n.out(0), n.iattr[0]);
    }).build();

    /** The same with a gate: the first weight makes twice as many numbers, and the first half gates the second. */
    private static final CustomOp THINK_GATED = CustomOp.builder("darkroomThinkGated").inputs(DType.F32, DType.F32, DType.F16, DType.F32, DType.F16, DType.F32).output((in, a) -> in[0].shape(), DType.F32).launch((e, n) -> {
        int rows = n.in(0).dim(1);
        int inner = n.in(2).dim(0) / 2;
        int total = rows * inner;
        HalfFloatArray moved = moved(e, n.in(0), n.in(1), n.fattr[0], n.iattr[0]);
        HalfFloatArray wide = e.sharedScratchF16("darkroomWide", 2 * total);
        HalfFloatArray gated = e.sharedScratchF16("darkroomGated", total);
        product(e, moved, n.in(2), wide, e.f32(n.in(3)), rows, GemmKernels.BIAS);
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Blocks::gated, e.context(), wide, gated, total, inner));
        product(e, gated, n.in(4), moved, e.f32(n.in(5)), rows, GemmKernels.BIAS);
        added(e, n.in(0), n.in(1), moved, n.out(0), n.iattr[0]);
    }).build();

    /** Where each head of each row says it is, in three directions. Inputs: x, by, the weights of gate and content, one below the other, and the last weight. */
    private static final CustomOp PLACE = CustomOp.builder("darkroomPlace").inputs(DType.F32, DType.F32, DType.F16, DType.F16).output((in, a) -> Shape.of(1, in[0].dim(1), in[3].dim(0)), DType.F32).launch((e, n) -> {
        int rows = n.in(0).dim(1);
        int inner = n.in(2).dim(0) / 2;
        int total = rows * inner;
        HalfFloatArray moved = moved(e, n.in(0), n.in(1), n.fattr[0], 0);
        HalfFloatArray wide = e.sharedScratchF16("darkroomPlaceWide", 2 * total);
        HalfFloatArray gated = e.sharedScratchF16("darkroomPlaceGated", total);
        product(e, moved, n.in(2), wide, null, rows, 0);
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Blocks::gated, e.context(), wide, gated, total, inner));
        fullProduct(e, gated, n.in(3), e.f32(n.out(0)), null, rows, 0);
    }).build();

    /** From the last layer to numbers of 32 bits. Inputs: x, by, the weight and the bias. */
    private static final CustomOp LEAVE = CustomOp.builder("darkroomLeavePlain").inputs(DType.F32, DType.F32, DType.F16, DType.F32).output((in, a) -> Shape.of(1, in[0].dim(1), in[2].dim(0)), DType.F32)
            .launch((e, n) -> fullProduct(e, moved(e, n.in(0), n.in(1), n.fattr[0], 0), n.in(2), e.f32(n.out(0)), e.f32(n.in(3)), n.in(0).dim(1), GemmKernels.BIAS)).build();

    static Tensor look(Tensor x, Tensor by, Tensor weight, Tensor bias, Tensor scaleQ, Tensor scaleK, float least) {
        return seen(ASK.apply(new int[0], new float[] {least}, x, by, weight, bias, scaleQ, scaleK));
    }

    /** @param one a row that stands for {@code many} */
    static Tensor lookTurned(Tensor x, Tensor by, Tensor weight, Tensor bias, Tensor scaleQ, Tensor scaleK, Tensor where, Tensor waves, float least, int one, int many) {
        return Together.see(ASK_TURNED.apply(new int[0], new float[] {least}, x, by, weight, bias, scaleQ, scaleK, where, waves), one, many);
    }

    static Tensor lookPlaced(Tensor x, Tensor by, Tensor weight, Tensor bias, Tensor cos, Tensor sin, int first, float least) {
        return seen(ASK_PLACED.apply(new int[] {first}, new float[] {least}, x, by, weight, bias, cos, sin));
    }

    private static Tensor seen(Tensor asked) {
        return Together.see(asked, 0, 1);
    }

    static Tensor question(Tensor x, Tensor by, Tensor weight, Tensor bias, Tensor scale, int first, float least) {
        return QUESTION.apply(new int[] {first}, new float[] {least}, x, by, weight, bias, scale);
    }

    static Tensor key(Tensor other, Tensor weight, Tensor bias, Tensor scale) {
        return KEY.apply(other, weight, bias, scale);
    }

    static Tensor value(Tensor other, Tensor weight, Tensor bias) {
        return VALUE.apply(other, weight, bias);
    }

    /** Every row looks at another table. */
    static Tensor lookAt(Tensor q, Tensor k, Tensor v) {
        int heads = q.dim(2) / HEAD;
        try (var _ = Autocast.enableHalf()) {
            return FlashAttention.bthd(q.reshape(1, q.dim(1), heads, HEAD), k.reshape(1, k.dim(1), heads, HEAD), v.reshape(1, v.dim(1), heads, HEAD), null, false, (float) (1 / Math.sqrt(HEAD)))
                    .reshape(1, q.dim(1), q.dim(2));
        }
    }

    static Tensor see(Tensor x, Tensor by, Tensor seen, Tensor weight, Tensor bias, int first) {
        return SEE.apply(new int[] {first}, new float[0], x, by, seen, weight, bias);
    }

    static Tensor think(Tensor x, Tensor by, Tensor in, Tensor inBias, Tensor out, Tensor outBias, int first, float least) {
        return THINK.apply(new int[] {first}, new float[] {least}, x, by, in, inBias, out, outBias);
    }

    static Tensor thinkGated(Tensor x, Tensor by, Tensor in, Tensor inBias, Tensor out, Tensor outBias, int first, float least) {
        return THINK_GATED.apply(new int[] {first}, new float[] {least}, x, by, in, inBias, out, outBias);
    }

    static Tensor place(Tensor x, Tensor by, Tensor wide, Tensor last, float least) {
        return PLACE.apply(new int[0], new float[] {least}, x, by, wide, last);
    }

    static Tensor leave(Tensor x, Tensor by, Tensor weight, Tensor bias, float least) {
        return LEAVE.apply(new int[0], new float[] {least}, x, by, weight, bias);
    }

    private static HalfFloatArray moved(Emitter e, Tensor x, Tensor by, float least, int first) {
        int rows = x.dim(1);
        int width = x.dim(2);
        FloatArray from = e.f32(x);
        FloatArray numbers = e.f32(by);
        HalfFloatArray y = e.sharedScratchF16("darkroomIn", rows * width);
        e.task(Emitter.blocks1D(rows, 128), (g, id) -> g.task(id, Blocks::moved, e.context(), from, numbers, y, rows, width, first, least));
        return y;
    }

    private static void asked(Emitter e, Tensor x, Tensor by, Tensor weight, Tensor bias, HalfFloatArray y, float least, int first) {
        product(e, moved(e, x, by, least, first), weight, y, e.f32(bias), x.dim(1), GemmKernels.BIAS);
    }

    private static void halved(Emitter e, Tensor x, Tensor weight, Tensor bias, HalfFloatArray y) {
        int total = x.numel();
        FloatArray from = e.f32(x);
        HalfFloatArray half = e.sharedScratchF16("darkroomHalf", total);
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Blocks::halved, e.context(), from, half, total));
        product(e, half, weight, y, e.f32(bias), x.dim(1), GemmKernels.BIAS);
    }

    private static void measure(Emitter e, HalfFloatArray y, Tensor scales, int rows, int width) {
        int heads = width / HEAD;
        int all = rows * heads;
        FloatArray scale = e.f32(scales);
        e.task(Emitter.blocks1D(all, HEAD), (g, id) -> g.task(id, Blocks::measuredAlone, e.context(), y, scale, all, heads));
    }

    private static void added(Emitter e, Tensor x, Tensor by, HalfFloatArray more, Tensor out, int first) {
        int total = x.numel();
        int width = x.dim(2);
        FloatArray from = e.f32(x);
        FloatArray numbers = e.f32(by);
        FloatArray y = e.f32(out);
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Blocks::added, e.context(), from, numbers, more, y, total, width, first + 2 * width));
    }

    private static void product(Emitter e, HalfFloatArray x, Tensor weight, HalfFloatArray y, FloatArray bias, int rows, int after) {
        if (!Libs.gemmHalfOut(e, x, e.f16(weight), y, bias, rows, weight.dim(0), weight.dim(1), 0, 1, after)) {
            throw new IllegalStateException("no 16-bit product: cuBLAS is missing");
        }
    }

    private static void fullProduct(Emitter e, HalfFloatArray x, Tensor weight, FloatArray y, FloatArray bias, int rows, int after) {
        if (!Libs.gemmF16(e, x, e.f16(weight), y, bias, rows, weight.dim(0), weight.dim(1), 0, 1, after)) {
            throw new IllegalStateException("no 16-bit product: cuBLAS is missing");
        }
    }

    /** Layer norm, then times and plus the numbers of {@code by}. 128 threads share a row. */
    static void moved(KernelContext kc, FloatArray x, FloatArray by, HalfFloatArray y, int rows, int width, int first, float least) {
        float[] sums = kc.allocateFloatLocalArray(128);
        int row = kc.groupIdx;
        int thread = kc.localIdx;
        if (row < rows) {
            int at = row * width;
            float sum = 0;
            for (int i = thread; i < width; i += 128) {
                sum += x.get(at + i);
            }
            sums[thread] = sum;
            kc.localBarrier();
            float mean = 0;
            for (int i = 0; i < 128; i++) {
                mean += sums[i];
            }
            mean = mean / width;
            kc.localBarrier();
            float squares = 0;
            for (int i = thread; i < width; i += 128) {
                float d = x.get(at + i) - mean;
                squares += d * d;
            }
            sums[thread] = squares;
            kc.localBarrier();
            float all = 0;
            for (int i = 0; i < 128; i++) {
                all += sums[i];
            }
            float spread = 1.0f / TornadoMath.sqrt(all / width + least);
            for (int i = thread; i < width; i += 128) {
                y.set(at + i, new HalfFloat((x.get(at + i) - mean) * spread * by.get(first + width + i) + by.get(first + i)));
            }
        }
    }

    static void added(KernelContext kc, FloatArray x, FloatArray by, HalfFloatArray more, FloatArray y, int total, int width, int gate) {
        int i = Kernels.one(kc, total);
        y.set(i, x.get(i) + more.get(i).getFloat32() * by.get(gate + i % width));
    }

    static void halved(KernelContext kc, FloatArray x, HalfFloatArray y, int total) {
        int i = Kernels.one(kc, total);
        y.set(i, new HalfFloat(x.get(i)));
    }

    static void gated(KernelContext kc, HalfFloatArray wide, HalfFloatArray y, int total, int inner) {
        int i = Kernels.one(kc, total);
        int at = i / inner * 2 * inner + i % inner;
        float gate = wide.get(at).getFloat32();
        y.set(i, new HalfFloat(gate / (1.0f + TornadoMath.exp(-gate)) * wide.get(at + inner).getFloat32()));
    }

    /** One head of one row becomes as long as its scale says. 64 threads share it. */
    static void measuredAlone(KernelContext kc, HalfFloatArray y, FloatArray scale, int all, int heads) {
        float[] squares = kc.allocateFloatLocalArray(64);
        int group = kc.groupIdx;
        int i = kc.localIdx;
        if (group < all) {
            float v = y.get(group * 64 + i).getFloat32();
            squares[i] = v * v;
            kc.localBarrier();
            float sum = 0;
            for (int j = 0; j < 64; j++) {
                sum += squares[j];
            }
            float by = 8.0f / TornadoMath.max(TornadoMath.sqrt(sum), 1e-12f);
            y.set(group * 64 + i, new HalfFloat(v * by * scale.get(group % heads * 64 + i)));
        }
    }

    /** The same for the questions and the keys of a row that also has values. 32 threads share a head, two neighbours each. */
    static void measured(KernelContext kc, HalfFloatArray y, FloatArray scaleQ, FloatArray scaleK, int all, int heads) {
        float[] squares = kc.allocateFloatLocalArray(32);
        int group = kc.groupIdx;
        int pair = kc.localIdx;
        if (group < all) {
            int head = group % (2 * heads); // the keys are behind the questions
            int at = (group / (2 * heads) * 3 * heads + head) * 64 + 2 * pair;
            float a = y.get(at).getFloat32();
            float b = y.get(at + 1).getFloat32();
            squares[pair] = a * a + b * b;
            kc.localBarrier();
            float sum = 0;
            for (int j = 0; j < 32; j++) {
                sum += squares[j];
            }
            float by = 8.0f / TornadoMath.max(TornadoMath.sqrt(sum), 1e-12f);
            int of = head % heads * 64 + 2 * pair;
            float first;
            float second;
            if (head < heads) {
                first = scaleQ.get(of);
                second = scaleQ.get(of + 1);
            } else {
                first = scaleK.get(of);
                second = scaleK.get(of + 1);
            }
            y.set(at, new HalfFloat(a * by * first));
            y.set(at + 1, new HalfFloat(b * by * second));
        }
    }

    /** The same, and each pair is turned first: 10 pairs by the first number of where the head is, 10 by the second, 12 by the third. */
    static void measuredTurned(KernelContext kc, HalfFloatArray y, FloatArray scaleQ, FloatArray scaleK, FloatArray where, FloatArray waves, int all, int heads) {
        float[] squares = kc.allocateFloatLocalArray(32);
        int group = kc.groupIdx;
        int pair = kc.localIdx;
        if (group < all) {
            int row = group / (2 * heads);
            int head = group % (2 * heads);
            int at = (row * 3 * heads + head) * 64 + 2 * pair;
            float a = y.get(at).getFloat32();
            float b = y.get(at + 1).getFloat32();
            squares[pair] = a * a + b * b;
            kc.localBarrier();
            float sum = 0;
            for (int j = 0; j < 32; j++) {
                sum += squares[j];
            }
            float by = 8.0f / TornadoMath.max(TornadoMath.sqrt(sum), 1e-12f);
            int direction = TornadoMath.min(pair / 10, 2);
            float angle = where.get((row * heads + head % heads) * 3 + direction) * waves.get(pair) * 3.14159265f;
            float c = TornadoMath.cos(angle) * by;
            float s = TornadoMath.sin(angle) * by;
            int of = head % heads * 64 + 2 * pair;
            float first;
            float second;
            if (head < heads) {
                first = scaleQ.get(of);
                second = scaleQ.get(of + 1);
            } else {
                first = scaleK.get(of);
                second = scaleK.get(of + 1);
            }
            y.set(at, new HalfFloat((a * c - b * s) * first));
            y.set(at + 1, new HalfFloat((a * s + b * c) * second));
        }
    }

    /** Turns the questions and keys of patches by where they are. The first half of a head's numbers and the second belong together. */
    static void placed(KernelContext kc, HalfFloatArray y, FloatArray cos, FloatArray sin, int all, int heads, int first) {
        int i = kc.globalIdx;
        if (i < all) {
            int pair = i % 32;
            int patch = i / (64 * heads);
            int at = ((first + patch) * 3 * heads + i / 32 % (2 * heads)) * 64 + pair;
            float a = y.get(at).getFloat32();
            float b = y.get(at + 32).getFloat32();
            float c = cos.get(patch * 32 + pair);
            float s = sin.get(patch * 32 + pair);
            y.set(at, new HalfFloat(a * c - b * s));
            y.set(at + 32, new HalfFloat(b * c + a * s));
        }
    }
}

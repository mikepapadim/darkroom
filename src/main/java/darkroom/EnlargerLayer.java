package darkroom;

import ai.beestream.jitnn.CustomOp;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import ai.beestream.jitnn.kernels.GemmKernels;
import ai.beestream.jitnn.natives.Libs;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/**
 * A layer of {@link Enlarger} as two operations of jitNN. All layers write what they need in between into the same four tables of 16 bits, which would not
 * fit on the GPU otherwise: a picture of 2048 x 2048 has 16384 places, and up to 8960 numbers for each of them.
 */
final class EnlargerLayer {

    private static final int WIDTH = Enlarger.WIDTH;
    private static final int HEAD = Nearby.HEAD;
    /** The most heads, and the most numbers of a place between the two products of {@link #think}, that a layer has. */
    private static final int HEADS = 20;
    private static final int WIDEST = 8960;

    private EnlargerLayer() {
    }

    /** The common tables. */
    private record Room(HalfFloatArray in, HalfFloatArray wide, HalfFloatArray out, HalfFloatArray weight) {

        Room(Emitter e, int places) {
            this(e.sharedScratchF16("darkroomIn", places * WIDTH), e.sharedScratchF16("darkroomWide", wide(places)), e.sharedScratchF16("darkroomOut", places * WIDTH),
                    e.sharedScratchF16("darkroomWeight", WIDEST * WIDTH));
        }

        static int wide(int places) {
            return places * 3 * HEADS * HEAD;
        }
    }

    /**
     * Every place looks at those around it. Inputs: x, the table with shift, scale and gate for each strength, what is always added for each strength, the weight and the
     * bias for questions, keys and values, the scales of questions and keys, cosine and sine, the last weight and its bias. Attributes: strength, rows, columns.
     */
    private static final CustomOp ATTEND = CustomOp.builder("darkroomAttend")
            .inputs(DType.F32, DType.F16, DType.F32, DType.Q8_0, DType.F32, DType.F32, DType.F32, DType.F32, DType.F32, DType.Q8_0, DType.F32).output((in, a) -> in[0].shape(), DType.F32).launch((e, n) -> {
                int strength = n.iattr[0];
                int rows = n.iattr[1];
                int cols = n.iattr[2];
                int places = rows * cols;
                int width = n.in(3).dim(0);
                int heads = width / 3 / HEAD;
                FloatArray x = e.f32(n.in(0));
                HalfFloatArray by = e.f16(n.in(1));
                FloatArray always = e.f32(n.in(2));
                FloatArray scaleQ = e.f32(n.in(5));
                FloatArray scaleK = e.f32(n.in(6));
                FloatArray cos = e.f32(n.in(7));
                FloatArray sin = e.f32(n.in(8));
                FloatArray y = e.f32(n.out(0));
                var room = new Room(e, places);
                moved(e, x, by, room.in(), places, 0, strength * 6 * WIDTH);
                product(e, room.in(), n.in(3), room, room.wide(), e.f32(n.in(4)), places, GemmKernels.BIAS);
                e.task(Emitter.blocks1D(2 * places * heads, 64), (g, id) -> g.task(id, EnlargerLayer::turn, e.context(), room.wide(), scaleQ, scaleK, cos, sin, places, heads));
                Nearby.see(e, room.wide(), room.out(), heads, rows, cols);
                product(e, room.out(), n.in(9), room, room.in(), e.f32(n.in(10)), places, GemmKernels.BIAS);
                int total = places * WIDTH;
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, EnlargerLayer::addBoth, e.context(), x, room.in(), by, always, y, total, WIDTH, (6 * strength + 2) * WIDTH, strength * WIDTH));
            }).build();

    /** Every place for itself. Inputs: x, the table with shift, scale and gate for each strength, and both weights. Attribute: the strength. */
    private static final CustomOp THINK = CustomOp.builder("darkroomThink").inputs(DType.F32, DType.F16, DType.Q8_0, DType.Q8_0).output((in, a) -> in[0].shape(), DType.F32).launch((e, n) -> {
        int first = (6 * n.iattr[0] + 3) * WIDTH;
        int places = n.in(0).dim(1);
        int width = n.in(2).dim(0);
        FloatArray x = e.f32(n.in(0));
        HalfFloatArray by = e.f16(n.in(1));
        FloatArray y = e.f32(n.out(0));
        FloatArray nothing = e.constantF32(new float[WIDEST]); // with a bias, cuBLAS does the GELU too
        var room = new Room(e, places);
        int most = Room.wide(places) / width;
        for (int done = 0; done < places; done += most) {
            int from = done;
            int count = Math.min(most, places - from);
            moved(e, x, by, room.in(), count, from, first);
            product(e, room.in(), n.in(2), room, room.wide(), nothing, count, GemmKernels.BIAS | GemmKernels.GELU);
            product(e, room.wide(), n.in(3), room, room.out(), null, count, 0);
            int total = count * WIDTH;
            e.task(Emitter.grid1D(total), (g, id) -> g.task(id, EnlargerLayer::add, e.context(), x, room.out(), by, y, total, WIDTH, from * WIDTH, first + 2 * WIDTH));
        }
    }).build();

    /** A product added to x once, between two layers. Inputs: x, the weight and the bias. */
    private static final CustomOp BRIDGE = CustomOp.builder("darkroomBridge").inputs(DType.F32, DType.F16, DType.F32).output((in, a) -> in[0].shape(), DType.F32).launch((e, n) -> {
        int places = n.in(0).dim(1);
        int total = places * WIDTH;
        FloatArray x = e.f32(n.in(0));
        FloatArray bias = e.f32(n.in(2));
        FloatArray y = e.f32(n.out(0));
        var room = new Room(e, places);
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, EnlargerLayer::halved, e.context(), x, room.in(), total));
        product(e, room.in(), e.f16(n.in(1)), WIDTH, room.out(), places);
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, EnlargerLayer::bridged, e.context(), x, room.out(), bias, y, total, WIDTH));
    }).build();

    /** From the last layer to the numbers of each place. Inputs: x, shift and scale, the weight and the bias. */
    private static final CustomOp LEAVE = CustomOp.builder("darkroomLeave").inputs(DType.F32, DType.F16, DType.F16, DType.F32)
            .output((in, a) -> Shape.of(1, in[0].dim(1), in[2].dim(0)), DType.F32).launch((e, n) -> {
                int places = n.in(0).dim(1);
                int width = n.in(2).dim(0);
                int total = places * width;
                FloatArray bias = e.f32(n.in(3));
                FloatArray y = e.f32(n.out(0));
                var room = new Room(e, places);
                moved(e, e.f32(n.in(0)), e.f16(n.in(1)), room.in(), places, 0, 0);
                product(e, room.in(), e.f16(n.in(2)), width, room.out(), places);
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, EnlargerLayer::left, e.context(), room.out(), bias, y, total, width));
            }).build();

    static Tensor attend(Tensor x, Tensor by, Tensor always, Tensor wide, Tensor bias, Tensor scaleQ, Tensor scaleK, Tensor cos, Tensor sin, Tensor out, Tensor lastBias, int strength, int rows, int cols) {
        return ATTEND.apply(new int[] {strength, rows, cols}, new float[0], x, by, always, wide, bias, scaleQ, scaleK, cos, sin, out, lastBias);
    }

    static Tensor think(Tensor x, Tensor by, Tensor wide, Tensor out, int strength) {
        return THINK.apply(new int[] {strength}, new float[0], x, by, wide, out);
    }

    static Tensor bridge(Tensor x, Tensor weight, Tensor bias) {
        return BRIDGE.apply(x, weight, bias);
    }

    static Tensor leave(Tensor x, Tensor by, Tensor weight, Tensor bias) {
        return LEAVE.apply(x, by, weight, bias);
    }

    /** Layer norm, then scale and shift, for some places. */
    static void moved(Emitter e, FloatArray x, HalfFloatArray by, HalfFloatArray y, int places, int from, int first) {
        e.task(Emitter.blocks1D(places, 128), (g, id) -> g.task(id, EnlargerLayer::moved, e.context(), x, by, y, places, WIDTH, from, first));
    }

    private static void product(Emitter e, HalfFloatArray x, Tensor weight, Room room, HalfFloatArray y, FloatArray bias, int places, int after) {
        int total = weight.numel();
        ByteArray packed = e.blocks(weight);
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, EnlargerLayer::unpacked, e.context(), packed, room.weight(), total));
        if (!Libs.gemmHalfOut(e, x, room.weight(), y, bias, places, weight.dim(0), weight.dim(1), 0, 1, after)) {
            throw new IllegalStateException("no 16-bit product: cuBLAS is missing");
        }
    }

    private static void product(Emitter e, HalfFloatArray x, HalfFloatArray weight, int width, HalfFloatArray y, int places) {
        if (!Libs.gemmHalfOut(e, x, weight, y, null, places, width, WIDTH, 0, 1, 0)) {
            throw new IllegalStateException("no 16-bit product: cuBLAS is missing");
        }
    }

    /** 32 numbers of 8 bits after the scale that they share. */
    static void unpacked(KernelContext kc, ByteArray packed, HalfFloatArray y, int total) {
        int i = Kernels.one(kc, total);
        int block = i / 32 * 34;
        y.set(i, new HalfFloat(packed.getHalfFloat(block).getFloat32() * packed.get(block + 2 + i % 32)));
    }

    /** 128 threads share one place. */
    static void moved(KernelContext kc, FloatArray x, HalfFloatArray by, HalfFloatArray y, int places, int width, int from, int first) {
        float[] sums = kc.allocateFloatLocalArray(128);
        int place = kc.groupIdx;
        int thread = kc.localIdx;
        if (place < places) {
            int at = (from + place) * width;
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
            float spread = 1.0f / TornadoMath.sqrt(all / width + 1e-5f);
            for (int i = thread; i < width; i += 128) {
                y.set(place * width + i, new HalfFloat((x.get(at + i) - mean) * spread * (1 + by.get(first + width + i).getFloat32()) + by.get(first + i).getFloat32()));
            }
        }
    }

    /** Questions and keys, where they are: normalised, and turned by the place that they belong to. 64 threads share one head of one place, two neighbours each. */
    static void turn(KernelContext kc, HalfFloatArray wide, FloatArray scaleQ, FloatArray scaleK, FloatArray cos, FloatArray sin, int places, int heads) {
        float[] squares = kc.allocateFloatLocalArray(64);
        int group = kc.groupIdx;
        int pair = kc.localIdx;
        if (group < 2 * places * heads) {
            int place = group / (2 * heads);
            int head = group % (2 * heads); // the keys are behind the questions
            int at = (place * 3 * heads + head) * 128 + 2 * pair;
            float a = wide.get(at).getFloat32();
            float b = wide.get(at + 1).getFloat32();
            squares[pair] = a * a + b * b;
            kc.localBarrier();
            float sum = 0;
            for (int i = 0; i < 64; i++) {
                sum += squares[i];
            }
            float by = 1.0f / TornadoMath.sqrt(sum / 128 + 1e-6f);
            if (head < heads) {
                a = a * scaleQ.get(2 * pair);
                b = b * scaleQ.get(2 * pair + 1);
            } else {
                a = a * scaleK.get(2 * pair);
                b = b * scaleK.get(2 * pair + 1);
            }
            float c = cos.get(place * 64 + pair) * by;
            float s = sin.get(place * 64 + pair) * by;
            wide.set(at, new HalfFloat(a * c - b * s));
            wide.set(at + 1, new HalfFloat(a * s + b * c));
        }
    }

    static void addBoth(KernelContext kc, FloatArray x, HalfFloatArray more, HalfFloatArray by, FloatArray always, FloatArray y, int total, int width, int gate, int first) {
        int i = Kernels.one(kc, total);
        y.set(i, x.get(i) + more.get(i).getFloat32() * by.get(gate + i % width).getFloat32() + always.get(first + i % width));
    }

    static void add(KernelContext kc, FloatArray x, HalfFloatArray more, HalfFloatArray by, FloatArray y, int total, int width, int from, int gate) {
        int i = Kernels.one(kc, total);
        y.set(from + i, x.get(from + i) + more.get(i).getFloat32() * by.get(gate + i % width).getFloat32());
    }

    static void halved(KernelContext kc, FloatArray x, HalfFloatArray y, int total) {
        int i = Kernels.one(kc, total);
        y.set(i, new HalfFloat(x.get(i)));
    }

    static void bridged(KernelContext kc, FloatArray x, HalfFloatArray more, FloatArray bias, FloatArray y, int total, int width) {
        int i = Kernels.one(kc, total);
        y.set(i, x.get(i) + more.get(i).getFloat32() + bias.get(i % width));
    }

    static void left(KernelContext kc, HalfFloatArray x, FloatArray bias, FloatArray y, int total, int width) {
        int i = Kernels.one(kc, total);
        y.set(i, x.get(i).getFloat32() + bias.get(i % width));
    }
}

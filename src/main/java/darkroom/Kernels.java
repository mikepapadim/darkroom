package darkroom;

import ai.beestream.jitnn.CustomOp;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import ai.beestream.jitnn.natives.Libs;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/** GPU kernels for pictures in 16 bits, [1, channels, rows, cols]. They run inside jitNN's plan, between its convolutions. */
final class Kernels {

    private static final int GROUPS = 32;
    /** How many numbers a strip holds, going in and coming out together. */
    private static final int NUMBERS_AT_ONCE = Integer.getInteger("strip.numbers", 1 << 23);

    private Kernels() {
    }

    /** Group norm over the whole picture, then SiLU. Inputs: x, the weight and the bias of the norm. */
    private static final CustomOp NORM_SILU = CustomOp.builder("darkroomNormSilu").inputs(DType.F16, DType.F32, DType.F32).output((in, a) -> in[0].shape(), DType.F16).launch((e, n) -> {
        int channels = n.in(0).dim(1);
        int plane = n.in(0).dim(2) * n.in(0).dim(3);
        int cols = n.in(0).dim(3);
        int lines = channels * n.in(0).dim(2);
        int total = channels * plane;
        HalfFloatArray x = e.f16(n.in(0));
        FloatArray weight = e.f32(n.in(1));
        FloatArray bias = e.f32(n.in(2));
        HalfFloatArray y = e.f16(n.out(0));
        FloatArray ofLines = e.scratch(2 * lines);
        FloatArray ofGroups = e.scratch(2 * GROUPS);
        e.task(Emitter.grid1D(lines), (g, id) -> g.task(id, Kernels::lineStatistics, e.context(), x, ofLines, lines, cols));
        e.task(Emitter.grid1D(GROUPS), (g, id) -> g.task(id, Kernels::groupStatistics, e.context(), ofLines, ofGroups, GROUPS, lines / GROUPS));
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::normSilu, e.context(), x, ofGroups, weight, bias, y, total, plane, channels / GROUPS));
    }).build();

    private static final CustomOp TWICE = CustomOp.builder("darkroomTwice").inputs(DType.F16)
            .output((in, a) -> Shape.of(1, in[0].dim(1), 2 * in[0].dim(2), 2 * in[0].dim(3)), DType.F16).launch((e, n) -> {
                int rows = n.in(0).dim(2);
                int cols = n.in(0).dim(3);
                int total = n.out(0).numel();
                HalfFloatArray x = e.f16(n.in(0));
                HalfFloatArray y = e.f16(n.out(0));
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::twice, e.context(), x, y, total, rows, cols));
            }).build();

    /**
     * A convolution over a few rows at a time, so that cuDNN's working memory stays small. Every strip has the same height, and one more row on
     * each side for a 3 x 3 convolution. Inputs: x, the weight and the bias.
     */
    private static final CustomOp CONVOLUTION = CustomOp.builder("darkroomConvolution").inputs(DType.F16, DType.F16, DType.F32)
            .output((in, a) -> Shape.of(1, in[1].dim(0), in[0].dim(2), in[0].dim(3)), DType.F16).launch((e, n) -> {
                int in = n.in(0).dim(1);
                int out = n.out(0).dim(1);
                int rows = n.in(0).dim(2);
                int cols = n.in(0).dim(3);
                int size = n.in(1).dim(2);
                int halo = size / 2;
                int window = Math.min(rows, Math.max(8, NUMBERS_AT_ONCE / ((in + out) * cols)));
                HalfFloatArray x = e.f16(n.in(0));
                HalfFloatArray weight = e.f16(n.in(1));
                FloatArray bias = e.f32(n.in(2));
                HalfFloatArray y = e.f16(n.out(0));
                int numbersIn = in * window * cols;
                int numbersOut = out * window * cols;
                HalfFloatArray stripIn = e.sharedScratchF16("darkroomStripIn", numbersIn);
                HalfFloatArray stripOut = e.sharedScratchF16("darkroomStripOut", numbersOut);
                for (int done = 0; done < rows;) {
                    int top = Math.clamp(done - halo, 0, rows - window);
                    int end = top + window == rows ? rows : top + window - halo;
                    int from = done;
                    e.task(Emitter.grid1D(numbersIn), (g, id) -> g.task(id, Kernels::cut, e.context(), x, stripIn, numbersIn, window * cols, rows * cols, top * cols));
                    if (!Libs.conv2dHalf(e, stripIn, weight, stripOut, null, 1, in, window, cols, out, window, cols, size, 1, halo, 0)) {
                        throw new IllegalStateException("no 16-bit convolution: cuDNN 9 is missing");
                    }
                    int points = (end - from) * cols;
                    int numbers = out * points;
                    e.task(Emitter.grid1D(numbers), (g, id) -> g.task(id, Kernels::paste, e.context(), stripOut, bias, y, numbers, points, window * cols, (from - top) * cols, rows * cols, from * cols));
                    done = end;
                }
            }).build();

    static Tensor convolution(Tensor x, Tensor weight, Tensor bias) {
        return CONVOLUTION.apply(x, weight, bias);
    }

    static Tensor normSilu(Tensor x, Tensor weight, Tensor bias) {
        return NORM_SILU.apply(x, weight, bias);
    }

    /** Every point becomes 2 x 2 points. */
    static Tensor twice(Tensor x) {
        return TWICE.apply(x);
    }

    /** Mean and variance of each line of each channel. */
    static void lineStatistics(KernelContext kc, HalfFloatArray x, FloatArray out, int lines, int cols) {
        int line = kc.globalIdx;
        if (line < lines) {
            float sum = 0;
            for (int i = 0; i < cols; i++) {
                sum += x.get(line * cols + i).getFloat32();
            }
            float mean = sum / cols;
            float squares = 0;
            for (int i = 0; i < cols; i++) {
                float d = x.get(line * cols + i).getFloat32() - mean;
                squares += d * d;
            }
            out.set(2 * line, mean);
            out.set(2 * line + 1, squares / cols);
        }
    }

    /** Mean, and one over the spread, of each group. Uses the distance of each line from the mean, which stays exact in 32 bits. */
    static void groupStatistics(KernelContext kc, FloatArray lines, FloatArray out, int groups, int each) {
        int group = kc.globalIdx;
        if (group < groups) {
            float sum = 0;
            for (int i = 0; i < each; i++) {
                sum += lines.get(2 * (group * each + i));
            }
            float mean = sum / each;
            float squares = 0;
            for (int i = 0; i < each; i++) {
                float d = lines.get(2 * (group * each + i)) - mean;
                squares += lines.get(2 * (group * each + i) + 1) + d * d;
            }
            out.set(2 * group, mean);
            out.set(2 * group + 1, 1.0f / TornadoMath.sqrt(squares / each + 1e-6f));
        }
    }

    static void normSilu(KernelContext kc, HalfFloatArray x, FloatArray groups, FloatArray weight, FloatArray bias, HalfFloatArray y, int total, int plane, int channelsInGroup) {
        int i = kc.globalIdx;
        if (i < total) {
            int channel = i / plane;
            int group = channel / channelsInGroup;
            float v = (x.get(i).getFloat32() - groups.get(2 * group)) * groups.get(2 * group + 1) * weight.get(channel) + bias.get(channel);
            y.set(i, new HalfFloat(v / (1.0f + TornadoMath.exp(-v))));
        }
    }

    static void twice(KernelContext kc, HalfFloatArray x, HalfFloatArray y, int total, int rows, int cols) {
        int i = kc.globalIdx;
        if (i < total) {
            int col = i % (2 * cols);
            int row = i / (2 * cols) % (2 * rows);
            int channel = i / (4 * rows * cols);
            y.set(i, x.get((channel * rows + row / 2) * cols + col / 2));
        }
    }

    /** Copies some rows of every channel. */
    static void cut(KernelContext kc, HalfFloatArray x, HalfFloatArray strip, int numbers, int stripPlane, int plane, int offset) {
        int i = kc.globalIdx;
        if (i < numbers) {
            strip.set(i, x.get(i / stripPlane * plane + offset + i % stripPlane));
        }
    }

    /** Puts the finished rows of every channel in their place, and adds the bias. */
    static void paste(KernelContext kc, HalfFloatArray strip, FloatArray bias, HalfFloatArray y, int numbers, int points, int stripPlane, int stripOffset, int plane, int offset) {
        int i = kc.globalIdx;
        if (i < numbers) {
            int channel = i / points;
            int point = i % points;
            y.set(channel * plane + offset + point, new HalfFloat(strip.get(channel * stripPlane + stripOffset + point).getFloat32() + bias.get(channel)));
        }
    }
}

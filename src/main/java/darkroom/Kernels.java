package darkroom;

import ai.beestream.jitnn.CustomOp;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/** GPU kernels for pictures in 16 bits, [1, channels, rows, cols]. They run inside jitNN's plan, between its convolutions. */
final class Kernels {

    private static final int GROUPS = 32;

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
}

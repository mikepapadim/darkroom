package darkroom;

import java.io.IOException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.function.UnaryOperator;
import java.util.stream.IntStream;

import org.jboss.logging.Logger;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/** Develops patches into pixels: the decoder of FLUX.2 for the painter, and that of FLUX.1 for the enlarger. */
final class Developer extends Layers {

    private static final Logger LOG = Logger.getLogger("Darkroom");
    private static final int STRIP = Integer.getInteger("strip", 62);

    /** Without a GPU, or with -Dstrips=true, everything runs in 32 bits and in strips, as in the reference. */
    private static final boolean ON_GPU = !"cpu".equals(System.getProperty("jitnn.backend")) && !Boolean.getBoolean("strips");

    /** Only FLUX.2 has them: its painter works with numbers of one size. */
    private final float[] mean;
    private final float[] spread;

    /** The weights on the GPU. */
    private final Map<String, Tensor> kept = new HashMap<>();

    Developer(Path file) throws IOException {
        super(file, "decoder.", "post_quant_conv.", "bn.running_");
        this.mean = weights.containsKey("bn.running_mean") ? weights.get("bn.running_mean").values() : null;
        this.spread = mean == null ? null : weights.get("bn.running_var").values().clone();
        for (int i = 0; mean != null && i < spread.length; i++) {
            spread[i] = (float) Math.sqrt(spread[i] + 1e-4);
        }
    }

    /** Patches [rows * cols, 128] to colours [3, 16 * rows, 16 * cols] from -1 to 1. */
    float[] develop(float[] patches, int rows, int cols) throws IOException {
        var pixels = new float[1][];
        develop(new float[][] {patches}, rows, cols, (_, developed) -> pixels[0] = developed);
        return pixels[0];
    }

    /** Hears of each picture as soon as it is developed. */
    interface Developed {

        void picture(int number, float[] pixels) throws IOException;
    }

    /**
     * Several pictures of one shape. The plan is built and the weights are copied only once.
     */
    void develop(float[][] pictures, int rows, int cols, Developed each) throws IOException {
        var points = new float[pictures.length][];
        for (int i = 0; i < points.length; i++) {
            points[i] = points(pictures[i], rows, cols);
        }
        developPoints(points, rows * 2, cols * 2, each);
    }

    /** The same for pictures that are points already, [channels, h, w]: each becomes 8 x 8 pixels. */
    void developPoints(float[][] pictures, int h, int w, Developed each) throws IOException {
        if (JitnnRuntime.onMetal()) {
            for (int i = 0; i < pictures.length; i++) {
                float[] pixels = onMetal(pictures[i], h, w);
                JitnnRuntime.reset();
                each.picture(i, pixels);
            }
            return;
        }
        try {
            for (int i = 0; i < pictures.length; i++) {
                each.picture(i, decode(pictures[i], h, w, kept));
            }
        } finally {
            if (!Gpu.stays()) {
                clear(kept);
            }
        }
    }

    /** The fast way if that works. */
    private float[] decode(float[] points, int h, int w, Map<String, Tensor> kept) {
        // what is left of the picture before may be too much for the next one, so it gets a second try on a clear GPU
        for (int attempt = kept.isEmpty() ? 1 : 0; ON_GPU && attempt < 2; attempt++) {
            try {
                return onGpu(points, h, w, kept);
            } catch (RuntimeException e) {
                clear(kept);
                if (attempt == 1) {
                    LOG.warnf("Developing the slow way, since the fast one did not work (it needs cuDNN 9 and about 2.5 GB on the GPU): %s", e.getMessage());
                }
            }
        }
        float[] middle = Grad.inference(() -> {
            Tensor p = Tensor.of(points, 1, channels(), h, w);
            p = weights.containsKey("post_quant_conv.weight") ? conv(p, "post_quant_conv", 0) : p;
            return middle(conv(p, "decoder.conv_in", 1), "decoder.");
        }).toFloatArray();
        JitnnRuntime.reset();
        var picture = new Planes(middle, 512, h, w);
        for (int block = 0; block < 4; block++) {
            String at = "decoder.up_blocks." + block + ".";
            for (int i = 0; i < 3; i++) {
                picture = residual(picture, at + "resnets." + i + ".");
            }
            if (block < 3) {
                picture = strips(picture, 2, p -> conv(F.upsampleNearest(p, 2), at + "upsamplers.0.conv", 1));
            }
        }
        return normalised(picture, "decoder.conv_norm_out", "decoder.conv_out").values();
    }

    private int channels() {
        return weights.get("decoder.conv_in.weight").dims()[1];
    }

    private float[] points(float[] patches, int rows, int cols) {
        // each patch holds 2 x 2 points with 32 numbers
        float[] points = new float[patches.length];
        for (int p = 0; p < rows * cols; p++) {
            for (int c = 0; c < 128; c++) {
                int y = p / cols * 2 + (c >> 1 & 1);
                int x = p % cols * 2 + (c & 1);
                points[((c >> 2) * rows * 2 + y) * cols * 2 + x] = patches[p * 128 + c] * spread[c] + mean[c];
            }
        }
        return points;
    }

    /** In 16 bits and without leaving the GPU. */
    private float[] onGpu(float[] points, int h, int w, Map<String, Tensor> kept) {
        Tensor pixels = Grad.inference(() -> {
            Tensor x = Tensor.of(points, 1, channels(), h, w).half();
            x = weights.containsKey("post_quant_conv.weight") ? halfConv(x, "post_quant_conv", kept) : x;
            x = halfMiddle(halfConv(x, "decoder.conv_in", kept), "decoder.", kept);
            for (int block = 0; block < 4; block++) {
                String at = "decoder.up_blocks." + block + ".";
                for (int i = 0; i < 3; i++) {
                    x = halfResidual(x, at + "resnets." + i + ".", kept);
                }
                if (block < 3) {
                    String twice = at + "upsamplers.0.conv";
                    x = Kernels.twiceConvolution(x, keep(twice + ".weight", kept), keep(twice + ".bias", kept));
                }
            }
            return halfNormConv(x, "decoder.conv_norm_out", "decoder.conv_out", null, kept).to(DType.F32);
        });
        return pixels.toFloatArray();
    }

    /** The whole decoder on a Mac, in 16 bits. The channels of a point lie beside each other there: [1, rows, cols, channels]. */
    private float[] onMetal(float[] points, int h, int w) {
        var kept = new HashMap<String, Tensor>();
        try {
            return Grad.inference(() -> {
                Tensor x = Tensor.of(points, 1, 32, h, w).permute(0, 2, 3, 1).half();
                x = metalConv(Metal.enlarge(metalConv(x, "post_quant_conv", kept), 1), "decoder.conv_in", kept);
                x = metalResidual(x, "decoder.mid_block.resnets.0.", kept);
                x = metalAttention(x, "decoder.mid_block.attentions.0.", kept);
                x = metalResidual(x, "decoder.mid_block.resnets.1.", kept);
                for (int block = 0; block < 4; block++) {
                    String at = "decoder.up_blocks." + block + ".";
                    for (int i = 0; i < 3; i++) {
                        x = metalResidual(x, at + "resnets." + i + ".", kept);
                    }
                    if (block < 3) {
                        x = metalConv(Metal.enlarge(x, 2), at + "upsamplers.0.conv", kept);
                    }
                }
                x = metalConv(metalNorm(x, "decoder.conv_norm_out", true, 1, kept), "decoder.conv_out", kept);
                return x.to(DType.F32).narrow(3, 0, 3).permute(0, 3, 1, 2);
            }).toFloatArray();
        } finally {
            kept.values().forEach(Tensor::release);
        }
    }

    private Tensor metalResidual(Tensor x, String at, Map<String, Tensor> kept) {
        Tensor y = metalConv(metalNorm(x, at + "norm1", true, 1, kept), at + "conv1", kept);
        y = metalConv(metalNorm(y, at + "norm2", true, 1, kept), at + "conv2", kept);
        return halfSum(y, weights.containsKey(at + "conv_shortcut.weight") ? metalConv(x, at + "conv_shortcut", kept) : x);
    }

    private Tensor metalNorm(Tensor x, String name, boolean silu, int border, Map<String, Tensor> kept) {
        return Metal.norm(x, keep(name + ".weight", kept), keep(name + ".bias", kept), silu, border);
    }

    /** A 3 x 3 convolution expects the border already. */
    private Tensor metalConv(Tensor x, String name, Map<String, Tensor> kept) {
        Weight w = weights.get(name + ".weight");
        int out = Math.ceilDiv(w.dims()[0], 64) * 64;
        int in = w.dims()[1];
        int places = w.dims()[2] * w.dims()[3];
        Tensor weight = kept.computeIfAbsent(name + ".weight", _ -> {
            float[] turned = new float[out * places * in]; // from [out, in, places]
            IntStream.range(0, w.dims()[0]).parallel().forEach(o -> {
                for (int i = 0; i < in; i++) {
                    for (int p = 0; p < places; p++) {
                        turned[(o * places + p) * in + i] = w.values()[(o * in + i) * places + p];
                    }
                }
            });
            return Tensor.persistentHalf(turned, new int[] {out, places, in});
        });
        Tensor bias = kept.computeIfAbsent(name + ".bias", n -> Tensor.persistent(Tensor.of(java.util.Arrays.copyOf(weights.get(n).values(), out), out)));
        return Metal.convolution(x, weight, bias, w.dims()[2]);
    }

    private Tensor metalAttention(Tensor x, String at, Map<String, Tensor> kept) {
        int c = x.dim(3);
        int points = x.dim(1) * x.dim(2);
        Tensor h = metalNorm(x, at + "group_norm", false, 0, kept).reshape(points, c);
        Tensor q = metalLinear(h, at + "to_q", kept);
        Tensor k = metalLinear(h, at + "to_k", kept).half();
        Tensor v = metalLinear(h, at + "to_v", kept).permute(1, 0).half();
        var parts = new Tensor[Math.ceilDiv(points, LOOKING)];
        for (int i = 0; i < parts.length; i++) {
            Tensor scores = Metal.product(q.narrow(0, i * LOOKING, Math.min(LOOKING, points - i * LOOKING)).half(), k).mul((float) (1 / Math.sqrt(c)));
            // the shares are too small for 16 bits as they are
            parts[i] = Metal.product(scores.softmax().mul(1024).half(), v).mul(1 / 1024f);
        }
        Tensor seen = parts.length == 1 ? parts[0] : Tensor.cat(0, parts);
        return halfSum(x, metalLinear(seen.half(), at + "to_out.0", kept).half().reshape(x.shape().dims()));
    }

    private Tensor metalLinear(Tensor x, String name, Map<String, Tensor> kept) {
        Weight w = weights.get(name + ".weight");
        return Metal.product(x, kept.computeIfAbsent(name + ".weight", _ -> Tensor.persistentHalf(w.values(), w.dims()))).add(keep(name + ".bias", kept));
    }

    /** A stack of images in the memory of the host. */
    private record Planes(float[] values, int channels, int rows, int cols) {
    }

    private Planes residual(Planes x, String at) {
        Planes h = normalised(normalised(x, at + "norm1", at + "conv1"), at + "norm2", at + "conv2");
        Planes same = weights.containsKey(at + "conv_shortcut.weight") ? strips(x, 1, p -> conv(p, at + "conv_shortcut", 0)) : x;
        IntStream.range(0, h.channels()).parallel().forEach(c -> {
            int plane = h.rows() * h.cols();
            for (int i = c * plane; i < (c + 1) * plane; i++) {
                h.values()[i] += same.values()[i];
            }
        });
        return h;
    }

    /** Group norm, SiLU and a convolution. The norm looks at the whole picture, so its numbers are counted first. */
    private Planes normalised(Planes x, String norm, String conv) {
        int c = x.channels();
        float[] weight = weights.get(norm + ".weight").values();
        float[] bias = weights.get(norm + ".bias").values();
        float[] scale = new float[c];
        float[] shift = new float[c];
        IntStream.range(0, 32).parallel().forEach(group -> {
            int size = c / 32 * x.rows() * x.cols();
            double sum = 0;
            double squares = 0;
            for (int i = group * size; i < (group + 1) * size; i++) {
                double v = x.values()[i];
                sum += v;
                squares += v * v;
            }
            double mean = sum / size;
            double spread = Math.sqrt(squares / size - mean * mean + 1e-6);
            for (int k = group * (c / 32); k < (group + 1) * (c / 32); k++) {
                scale[k] = (float) (weight[k] / spread);
                shift[k] = (float) (bias[k] - mean * weight[k] / spread);
            }
        });
        return strips(x, 1, p -> conv(p.mul(Tensor.of(scale, 1, c, 1, 1)).add(Tensor.of(shift, 1, c, 1, 1)).silu(), conv, 1));
    }

    /** Works on some rows at a time, with one more row on each side, which the 3 x 3 convolutions look at. */
    private static Planes strips(Planes x, int up, UnaryOperator<Tensor> work) {
        int window = Math.min(x.rows(), STRIP + 2);
        float[] result = null;
        int channels = 0;
        int cols = x.cols();
        for (int done = 0; done < x.rows();) {
            int top = Math.clamp(done - 1, 0, x.rows() - window);
            int end = top + window == x.rows() ? x.rows() : top + window - 1;
            float[] part = new float[x.channels() * window * cols];
            for (int c = 0; c < x.channels(); c++) {
                System.arraycopy(x.values(), (c * x.rows() + top) * cols, part, c * window * cols, window * cols);
            }
            Tensor y = Grad.inference(() -> work.apply(Tensor.of(part, 1, x.channels(), window, cols)));
            channels = y.dim(1);
            float[] out = y.toFloatArray();
            y.release();
            if (result == null) {
                result = new float[channels * x.rows() * up * cols * up];
            }
            for (int c = 0; c < channels; c++) {
                System.arraycopy(out, (c * window + done - top) * up * cols * up, result, (c * x.rows() + done) * up * cols * up, (end - done) * up * cols * up);
            }
            done = end;
        }
        return new Planes(result, channels, x.rows() * up, cols * up);
    }
}

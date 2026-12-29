package darkroom;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.function.UnaryOperator;
import java.util.stream.IntStream;

import org.jboss.logging.Logger;

import ai.beestream.jitnn.Autocast;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.io.SafeTensors;

/** Develops the painter's patches into pixels: the decoder of FLUX.2. */
final class Developer {

    private static final Logger LOG = Logger.getLogger("Darkroom");
    private static final int STRIP = Integer.getInteger("strip", 62);

    private static final int LOOKING = 2048;

    /** Without a GPU, or with -Dstrips=true, everything runs in 32 bits and in strips, as in the reference. */
    private static final boolean ON_GPU = !"cpu".equals(System.getProperty("jitnn.backend")) && !Boolean.getBoolean("strips");

    /** Numbers in the memory of the host. */
    private record Weight(float[] values, int[] dims) {
    }

    private final Map<String, Weight> weights = new HashMap<>();
    private final float[] mean;
    private final float[] spread;

    Developer(Path file) throws IOException {
        float[] mean = null;
        float[] variance = null;
        for (var entry : SafeTensors.readHeader(file).entries().entrySet()) {
            String name = entry.getKey();
            if (name.equals("bn.running_mean")) {
                mean = floats(file, entry.getValue());
            } else if (name.equals("bn.running_var")) {
                variance = floats(file, entry.getValue());
            } else if (name.startsWith("decoder.") || name.startsWith("post_quant_conv.")) {
                int[] dims = java.util.Arrays.stream(entry.getValue().shape()).mapToInt(Math::toIntExact).toArray();
                weights.put(name, new Weight(floats(file, entry.getValue()), dims));
            }
        }
        this.mean = mean;
        this.spread = new float[variance.length];
        for (int i = 0; i < spread.length; i++) {
            spread[i] = (float) Math.sqrt(variance[i] + 1e-4);
        }
    }

    private static float[] floats(Path file, SafeTensors.Entry entry) throws IOException {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bytes = arena.allocate(entry.bytes(), 8);
            SafeTensors.read(file, entry, bytes);
            float[] values = new float[(int) entry.numel()];
            for (int i = 0; i < values.length; i++) {
                values[i] = Float.intBitsToFloat(bytes.getAtIndex(ValueLayout.JAVA_SHORT, i) << 16); // BF16
            }
            return values;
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
     * Several pictures of one shape. Each half of the decoder goes over all of them before the GPU is cleared, so its plan is built and its
     * weights are copied only once.
     */
    void develop(float[][] pictures, int rows, int cols, Developed each) throws IOException {
        int h = rows * 2;
        int w = cols * 2;
        if (JitnnRuntime.onMetal()) {
            for (int i = 0; i < pictures.length; i++) {
                float[] pixels = onMetal(points(pictures[i], rows, cols), h, w);
                JitnnRuntime.reset();
                each.picture(i, pixels);
            }
            return;
        }
        var middles = new float[pictures.length][];
        for (int i = 0; i < pictures.length; i++) {
            middles[i] = middle(pictures[i], rows, cols);
        }
        JitnnRuntime.reset();
        var kept = new HashMap<String, Tensor>();
        try {
            for (int i = 0; i < middles.length; i++) {
                each.picture(i, enlarge(middles[i], h, w, kept));
                middles[i] = null;
            }
        } finally {
            clear(kept);
        }
    }

    private final Map<String, Tensor> staying = new HashMap<>();

    /** One small picture, after which the plans and the weights stay on the GPU for the next one, until {@link #leave}. */
    float[] developAndStay(float[] patches, int rows, int cols) throws IOException {
        if (JitnnRuntime.onMetal() || !ON_GPU) {
            return develop(patches, rows, cols);
        }
        return onGpu(middle(patches, rows, cols), rows * 2, cols * 2, staying);
    }

    /** Before the GPU is cleared by somebody else. */
    void leave() {
        staying.values().forEach(Tensor::release);
        staying.clear();
    }

    private static void clear(Map<String, Tensor> kept) {
        kept.values().forEach(Tensor::release);
        kept.clear();
        JitnnRuntime.reset();
    }

    /** The large part of the decoder, the fast way if that works. */
    private float[] enlarge(float[] middle, int h, int w, Map<String, Tensor> kept) {
        // what is left of the picture before may be too much for the next one, so it gets a second try on a clear GPU
        for (int attempt = kept.isEmpty() ? 1 : 0; ON_GPU && attempt < 2; attempt++) {
            try {
                return onGpu(middle, h, w, kept);
            } catch (RuntimeException e) {
                clear(kept);
                if (attempt == 1) {
                    LOG.warnf("Developing the slow way, since the fast one did not work (it needs cuDNN 9 and about 2.5 GB on the GPU): %s", e.getMessage());
                }
            }
        }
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

    /** The small part of the decoder, up to the first enlargement. */
    private float[] middle(float[] patches, int rows, int cols) {
        float[] points = points(patches, rows, cols);
        return Grad.inference(() -> {
            Tensor p = conv(conv(Tensor.of(points, 1, 32, rows * 2, cols * 2), "post_quant_conv", 0), "decoder.conv_in", 1);
            p = attention(residual(p, "decoder.mid_block.resnets.0."), "decoder.mid_block.attentions.0.");
            return residual(p, "decoder.mid_block.resnets.1.");
        }).toFloatArray();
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

    /** The large part of the decoder, in 16 bits and without leaving the GPU. */
    private float[] onGpu(float[] middle, int h, int w, Map<String, Tensor> kept) {
        Tensor pixels = Grad.inference(() -> {
            Tensor x = Tensor.of(middle, 1, 512, h, w).half();
            for (int block = 0; block < 4; block++) {
                String at = "decoder.up_blocks." + block + ".";
                for (int i = 0; i < 3; i++) {
                    String layer = at + "resnets." + i + ".";
                    Tensor y = halfConv(halfNorm(x, layer + "norm1", kept), layer + "conv1", kept);
                    y = halfConv(halfNorm(y, layer + "norm2", kept), layer + "conv2", kept);
                    x = halfSum(y, weights.containsKey(layer + "conv_shortcut.weight") ? halfConv(x, layer + "conv_shortcut", kept) : x);
                }
                if (block < 3) {
                    x = halfConv(Kernels.twice(x), at + "upsamplers.0.conv", kept);
                }
            }
            return halfConv(halfNorm(x, "decoder.conv_norm_out", kept), "decoder.conv_out", kept).to(DType.F32);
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

    private Tensor halfNorm(Tensor x, String name, Map<String, Tensor> kept) {
        return Kernels.normSilu(x, keep(name + ".weight", kept), keep(name + ".bias", kept));
    }

    private static Tensor halfSum(Tensor a, Tensor b) {
        try (var half = Autocast.enableHalf()) {
            return a.add(b);
        }
    }

    private Tensor halfConv(Tensor x, String name, Map<String, Tensor> kept) {
        return Kernels.convolution(x, keep(name + ".weight", kept), keep(name + ".bias", kept));
    }

    /** A weight that stays on the GPU: in 16 bits for a convolution, in 32 for a norm or a bias. */
    private Tensor keep(String name, Map<String, Tensor> kept) {
        return kept.computeIfAbsent(name, n -> {
            Weight w = weights.get(n);
            return w.dims().length == 4 ? Tensor.persistentHalf(w.values(), w.dims()) : Tensor.persistent(Tensor.of(w.values(), w.dims()));
        });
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

    private Tensor residual(Tensor x, String at) {
        Tensor h = conv(norm(x, at + "norm1").silu(), at + "conv1", 1);
        h = conv(norm(h, at + "norm2").silu(), at + "conv2", 1);
        return h.add(weights.containsKey(at + "conv_shortcut.weight") ? conv(x, at + "conv_shortcut", 0) : x);
    }

    private Tensor attention(Tensor x, String at) {
        int c = x.dim(1);
        int points = x.dim(2) * x.dim(3);
        Tensor h = norm(x, at + "group_norm").reshape(1, c, points).permute(0, 2, 1);
        Tensor q = linear(h, at + "to_q");
        Tensor k = linear(h, at + "to_k");
        Tensor v = linear(h, at + "to_v");
        // every point looks at every point, some at a time: the whole table would take 1 GB for a picture of 1024 x 1024
        var parts = new Tensor[Math.ceilDiv(points, LOOKING)];
        for (int i = 0; i < parts.length; i++) {
            parts[i] = F.scaledDotProductAttention(q.slice(1, i * LOOKING, Math.min(points, (i + 1) * LOOKING)), k, v, null, false, -1);
        }
        Tensor seen = parts.length == 1 ? parts[0] : Tensor.cat(1, parts);
        return x.add(linear(seen, at + "to_out.0").permute(0, 2, 1).reshape(1, c, x.dim(2), x.dim(3)));
    }

    private Tensor linear(Tensor x, String name) {
        return F.linear(x, weight(name + ".weight"), weight(name + ".bias"));
    }

    private Tensor norm(Tensor x, String name) {
        return F.groupNorm(x, 32, weight(name + ".weight"), weight(name + ".bias"), 1e-6f);
    }

    private Tensor conv(Tensor x, String name, int padding) {
        return F.conv2d(x, weight(name + ".weight"), weight(name + ".bias"), 1, padding, 1, 1);
    }

    /** An input, not a constant: layers of the same shape then share one compiled plan. */
    private Tensor weight(String name) {
        Weight w = weights.get(name);
        return Tensor.of(w.values(), w.dims());
    }
}

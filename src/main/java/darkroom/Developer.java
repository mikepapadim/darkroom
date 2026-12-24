package darkroom;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.io.SafeTensors;

/** Develops the painter's patches into pixels: the decoder of FLUX.2. */
final class Developer {

    private final Map<String, Tensor> weights = new HashMap<>();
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
                weights.put(name, Tensor.persistent(Tensor.of(floats(file, entry.getValue()), dims)));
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
    float[] develop(float[] patches, int rows, int cols) {
        // each patch holds 2 x 2 points with 32 numbers
        float[] points = new float[patches.length];
        for (int p = 0; p < rows * cols; p++) {
            for (int c = 0; c < 128; c++) {
                int y = p / cols * 2 + (c >> 1 & 1);
                int x = p % cols * 2 + (c & 1);
                points[((c >> 2) * rows * 2 + y) * cols * 2 + x] = patches[p * 128 + c] * spread[c] + mean[c];
            }
        }
        try (var half = Boolean.getBoolean("half") ? ai.beestream.jitnn.Autocast.enableHalf() : null) {
            return Grad.inference(() -> {
            Tensor x = conv(Tensor.of(points, 1, 32, rows * 2, cols * 2), "post_quant_conv", 0);
            x = conv(x, "decoder.conv_in", 1);
            x = residual(x, "decoder.mid_block.resnets.0.");
            x = attention(x, "decoder.mid_block.attentions.0.");
            x = residual(x, "decoder.mid_block.resnets.1.");
            for (int block = 0; block < 4; block++) {
                for (int i = 0; i < 3; i++) {
                    x = residual(x, "decoder.up_blocks." + block + ".resnets." + i + ".");
                }
                if (block < 3) {
                    x = conv(F.upsampleNearest(x, 2), "decoder.up_blocks." + block + ".upsamplers.0.conv", 1);
                }
            }
            return conv(norm(x, "decoder.conv_norm_out").silu(), "decoder.conv_out", 1);
        }).toFloatArray();
        }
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
        Tensor seen = F.scaledDotProductAttention(linear(h, at + "to_q"), linear(h, at + "to_k"), linear(h, at + "to_v"), null, false, -1);
        return x.add(linear(seen, at + "to_out.0").permute(0, 2, 1).reshape(1, c, x.dim(2), x.dim(3)));
    }

    private Tensor linear(Tensor x, String name) {
        return F.linear(x, weights.get(name + ".weight"), weights.get(name + ".bias"));
    }

    private Tensor norm(Tensor x, String name) {
        return F.groupNorm(x, 32, weights.get(name + ".weight"), weights.get(name + ".bias"), 1e-6f);
    }

    private Tensor conv(Tensor x, String name, int padding) {
        return F.conv2d(x, weights.get(name + ".weight"), weights.get(name + ".bias"), 1, padding, 1, 1);
    }
}

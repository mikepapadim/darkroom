package darkroom;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

import ai.beestream.jitnn.Autocast;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.io.SafeTensors;

/** What turning points into pixels and pixels into points have in common: the weights of one file, and the layers of an autoencoder of FLUX. */
abstract class Layers {

    static final int LOOKING = 2048;

    /** Numbers in the memory of the host. */
    record Weight(float[] values, int[] dims) {
    }

    final Map<String, Weight> weights = new HashMap<>();

    /** Reads the weights whose names begin like this. */
    Layers(Path file, String... beginnings) throws IOException {
        for (var entry : SafeTensors.readHeader(file).entries().entrySet()) {
            if (Arrays.stream(beginnings).anyMatch(entry.getKey()::startsWith)) {
                int[] dims = Arrays.stream(entry.getValue().shape()).mapToInt(Math::toIntExact).toArray();
                weights.put(entry.getKey(), new Weight(floats(file, entry.getValue()), dims));
            }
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

    static void clear(Map<String, Tensor> kept) {
        kept.values().forEach(Tensor::release);
        kept.clear();
        JitnnRuntime.reset();
    }

    /** Two blocks at the lowest resolution, and between them every point looks at every point. */
    Tensor middle(Tensor x, String at) {
        return residual(attention(residual(x, at + "mid_block.resnets.0."), at + "mid_block.attentions.0."), at + "mid_block.resnets.1.");
    }

    Tensor halfMiddle(Tensor x, String at, Map<String, Tensor> kept) {
        x = halfResidual(x, at + "mid_block.resnets.0.", kept);
        String all = at + "mid_block.attentions.0.";
        Tensor h = Kernels.norm(x, keep(all + "group_norm.weight", kept), keep(all + "group_norm.bias", kept));
        Tensor seen = Kernels.look(halfConv(h, all + "to_q", kept), halfConv(h, all + "to_k", kept), halfConv(h, all + "to_v", kept));
        return halfResidual(halfSum(x, halfConv(seen, all + "to_out.0", kept)), at + "mid_block.resnets.1.", kept);
    }

    Tensor halfResidual(Tensor x, String at, Map<String, Tensor> kept) {
        Tensor y = halfNormConv(x, at + "norm1", at + "conv1", null, kept);
        return halfNormConv(y, at + "norm2", at + "conv2", weights.containsKey(at + "conv_shortcut.weight") ? halfConv(x, at + "conv_shortcut", kept) : x, kept);
    }

    /** @param same what the result is added to, or null */
    Tensor halfNormConv(Tensor x, String norm, String conv, Tensor same, Map<String, Tensor> kept) {
        return Kernels.normConvolution(x, keep(norm + ".weight", kept), keep(norm + ".bias", kept), keep(conv + ".weight", kept), keep(conv + ".bias", kept), same);
    }

    static Tensor halfSum(Tensor a, Tensor b) {
        try (var half = Autocast.enableHalf()) {
            return a.add(b);
        }
    }

    Tensor halfConv(Tensor x, String name, Map<String, Tensor> kept) {
        return Kernels.convolution(x, keep(name + ".weight", kept), keep(name + ".bias", kept));
    }

    /** A weight that stays on the GPU: in 16 bits for a convolution or a product, in 32 for a norm or a bias. */
    Tensor keep(String name, Map<String, Tensor> kept) {
        return kept.computeIfAbsent(name, n -> {
            Weight w = weights.get(n);
            return switch (w.dims().length) {
                case 4 -> Tensor.persistentHalf(w.values(), w.dims());
                case 2 -> Tensor.persistentHalf(w.values(), w.dims()[0], w.dims()[1], 1, 1); // the same as a convolution of 1 x 1
                default -> Tensor.persistent(Tensor.of(w.values(), w.dims()));
            };
        });
    }

    Tensor residual(Tensor x, String at) {
        Tensor h = conv(norm(x, at + "norm1").silu(), at + "conv1", 1);
        h = conv(norm(h, at + "norm2").silu(), at + "conv2", 1);
        return h.add(weights.containsKey(at + "conv_shortcut.weight") ? conv(x, at + "conv_shortcut", 0) : x);
    }

    Tensor attention(Tensor x, String at) {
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

    Tensor linear(Tensor x, String name) {
        return F.linear(x, weight(name + ".weight"), weight(name + ".bias"));
    }

    Tensor norm(Tensor x, String name) {
        return F.groupNorm(x, 32, weight(name + ".weight"), weight(name + ".bias"), 1e-6f);
    }

    Tensor conv(Tensor x, String name, int padding) {
        return F.conv2d(x, weight(name + ".weight"), weight(name + ".bias"), 1, padding, 1, 1);
    }

    /** An input, not a constant: layers of the same shape then share one compiled plan. */
    Tensor weight(String name) {
        Weight w = weights.get(name);
        return Tensor.of(w.values(), w.dims());
    }
}

package darkroom;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

import ai.beestream.jitnn.Autocast;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;

/**
 * Kandinsky ImageSR 2.0 Flash: looks once at an enlarged and therefore blurred picture, and says in which direction the sharp one lies. It works on
 * points of {@link Scanner}, four of them at a time, and each place sees only the 31 x 31 places around it. Needs an NVIDIA GPU.
 */
final class Enlarger {

    /** Numbers of a point. */
    static final int CHANNELS = 16;
    private static final int WIDTH = 2560;
    private static final int HEAD = 128;
    private static final int LAYERS = 47;
    /** What the first layers saw is added again before this one. */
    private static final int BRIDGE = 35;

    /** The strengths that are in the file. */
    private static final List<Float> STRENGTHS = List.of(.005f, .01f, .015f, .02f, .025f, .035f, .05f, .07f, .086f, .1f, .118f, .134f, .15f, .17f, .18f, .1885f, .207f, .21f, .2255f, .244f,
            .27f, .278f, .3f, .312f, .346f, .38f);

    /** How many numbers a table may have that lives only for one product. */
    private static final int AT_ONCE = 1 << 27;

    private final Weights weights;

    Enlarger(Path weights) throws IOException {
        this.weights = new Weights(weights, DType.BF16);
    }

    /** The publishers' choice for a picture made so many times larger. */
    static float strength(int times) {
        return times == 2 ? .15f : .244f;
    }

    /** Points [16, rows, cols] of a blurred picture to those of a sharp one. */
    float[] sharpen(float[] points, int rows, int cols, float strength) {
        var places = new Places(rows / 2, cols / 2);
        float[] way = look(Tensor.of(patches(points, places), 1, places.count(), 4 * CHANNELS), places, STRENGTHS.indexOf(strength)).toFloatArray();
        var sharp = new float[points.length];
        for (int i = 0; i < way.length; i++) {
            int at = point(i / (4 * CHANNELS), i % 4, i % (4 * CHANNELS) / 4, places);
            sharp[at] = points[at] - strength * way[i];
        }
        return sharp;
    }

    /** Four neighbouring points each. They go in point by point, and come out number by number. */
    private static float[] patches(float[] points, Places places) {
        var patches = new float[points.length];
        for (int i = 0; i < patches.length; i++) {
            patches[i] = points[point(i / (4 * CHANNELS), i % (4 * CHANNELS) / CHANNELS, i % CHANNELS, places)];
        }
        return patches;
    }

    private static int point(int place, int corner, int channel, Places places) {
        int row = place / places.cols() * 2 + corner / 2;
        int col = place % places.cols() * 2 + corner % 2;
        return (channel * 2 * places.rows() + row) * 2 * places.cols() + col;
    }

    private Tensor look(Tensor patches, Places places, int strength) {
        Tensor[] turn = turns(places);
        return Grad.inference(() -> {
            Tensor x = dense(patches, "visual_embeddings.in_layer");
            for (int i = 0; i < LAYERS; i++) {
                String at = "visual_transformer_blocks." + i + ".";
                if (i == BRIDGE) {
                    x = x.add(F.linear(x, weights.get("bridge.weight").to(DType.F32), null)).add(weights.get("bridge_bias"));
                }
                Tensor[] by = weights.get(at + "visual_modulation_table").to(DType.F32).narrow(0, strength, 1).reshape(1, 1, 6 * WIDTH).chunk(6, 2);
                Tensor always = weights.get(at + "xattn_bias_table").narrow(0, strength, 1).reshape(1, 1, WIDTH);
                x = x.add(attention(moved(x, by[0], by[1]), at + "self_attention.", places, turn).mul(by[2])).add(always);
                x = x.add(think(moved(x, by[3], by[4]), at + "feed_forward.").mul(by[5]));
            }
            Tensor time = weights.get("time_embed_table").narrow(0, strength, 1).silu();
            Tensor[] last = dense(time, "out_layer.modulation.out_layer").reshape(1, 1, 2 * WIDTH).chunk(2, 2);
            return dense(moved(x, last[0], last[1]), "out_layer.out_layer");
        });
    }

    private Tensor attention(Tensor x, String at, Places places, Tensor[] turn) {
        Tensor wide = weights.linear(x, at + "qkv.weight").add(weights.get(at + "qkv.bias").to(DType.F32));
        int heads = wide.dim(2) / 3 / HEAD;
        Tensor q = Kernels.turned(wide, 0, weights.get(at + "query_norm.weight"), turn[0], turn[1], heads);
        Tensor k = Kernels.turned(wide, heads * HEAD, weights.get(at + "key_norm.weight"), turn[0], turn[1], heads);
        Tensor v = Kernels.columns(wide, 2 * heads * HEAD, heads);
        int blocks = Math.max(1, AT_ONCE / (places.around() * heads * HEAD));
        var seen = new Tensor[Math.ceilDiv(places.blocks(), blocks)];
        for (int i = 0; i < seen.length; i++) {
            int first = i * blocks;
            int count = Math.min(blocks, places.blocks() - first);
            Tensor asking = Kernels.block(q, places, first, count);
            Tensor asked = Kernels.around(k, places, first, count);
            Tensor told = Kernels.around(v, places, first, count);
            Tensor unseen = Kernels.unseen(q, places, first, count);
            try (var _ = Autocast.enableHalf()) { // not around the kernels above, as it would give them 32 bits
                seen[i] = F.scaledDotProductAttentionBTHD(asking, asked, told, unseen, false, -1);
            }
        }
        return weights.linear(Kernels.placed(places, seen), at + "out_layer.weight").add(weights.get(at + "out_layer.bias").to(DType.F32));
    }

    private Tensor think(Tensor x, String at) {
        int words = x.dim(1);
        int most = AT_ONCE / weights.rows(at + "in_layer.weight");
        var parts = new Tensor[Math.ceilDiv(words, most)];
        for (int i = 0; i < parts.length; i++) {
            Tensor part = parts.length == 1 ? x : x.narrow(1, i * most, Math.min(most, words - i * most));
            parts[i] = weights.linear(weights.linear(part, at + "in_layer.weight").gelu(), at + "out_layer.weight");
        }
        return parts.length == 1 ? parts[0] : Tensor.cat(1, parts);
    }

    private static Tensor moved(Tensor x, Tensor shift, Tensor scale) {
        return F.layerNorm(x, Tensor.ones(WIDTH), null, 1e-5f).mul(scale.add(1)).add(shift);
    }

    private Tensor dense(Tensor x, String name) {
        return F.linear(x, weights.get(name + ".weight").to(DType.F32), weights.get(name + ".bias").to(DType.F32));
    }

    /** Cosine and sine for each place: 16 angles that are always zero, 24 for its row and 24 for its column. */
    private static Tensor[] turns(Places places) {
        var cos = new float[places.count() * 64];
        var sin = new float[places.count() * 64];
        for (int i = 0; i < cos.length; i++) {
            int place = i / 64;
            int number = i % 64 - 16;
            double angle = number < 0 ? 0 : (number < 24 ? place / places.cols() : place % places.cols()) * Math.pow(10000, -(number % 24) / 24.0);
            cos[i] = (float) Math.cos(angle);
            sin[i] = (float) Math.sin(angle);
        }
        return new Tensor[] {Tensor.of(cos, cos.length), Tensor.of(sin, sin.length)};
    }

    void release() {
        weights.release();
    }
}

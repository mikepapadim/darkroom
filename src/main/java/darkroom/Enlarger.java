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
    static final int WIDTH = 2560;
    private static final int LAYERS = 47;
    /** What the first layers saw is added again before this one. */
    private static final int BRIDGE = 35;

    /** The strengths that are in the file. */
    private static final List<Float> STRENGTHS = List.of(.005f, .01f, .015f, .02f, .025f, .035f, .05f, .07f, .086f, .1f, .118f, .134f, .15f, .17f, .18f, .1885f, .207f, .21f, .2255f, .244f,
            .27f, .278f, .3f, .312f, .346f, .38f);

    /** Four points each. */
    private record Places(int rows, int cols) {

        int count() {
            return rows * cols;
        }
    }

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
                if (i == BRIDGE) {
                    x = x.add(half(x, "bridge.weight")).add(weights.get("bridge_bias"));
                }
                String at = "visual_transformer_blocks." + i + ".";
                Tensor by = weights.get(at + "visual_modulation_table");
                x = EnlargerLayer.attend(x, by, weights.get(at + "xattn_bias_table"), weights.get(at + "self_attention.qkv.weight"), full(at + "self_attention.qkv.bias"),
                        weights.get(at + "self_attention.query_norm.weight"), weights.get(at + "self_attention.key_norm.weight"), turn[0], turn[1],
                        weights.get(at + "self_attention.out_layer.weight"), full(at + "self_attention.out_layer.bias"), strength, places.rows(), places.cols());
                x = EnlargerLayer.think(x, by, weights.get(at + "feed_forward.in_layer.weight"), weights.get(at + "feed_forward.out_layer.weight"), strength);
            }
            Tensor time = weights.get("time_embed_table").narrow(0, strength, 1).silu();
            Tensor[] last = dense(time, "out_layer.modulation.out_layer").reshape(1, 1, 2 * WIDTH).chunk(2, 2);
            return dense(F.layerNorm(x, Tensor.ones(WIDTH), null, 1e-5f).mul(last[1].add(1)).add(last[0]), "out_layer.out_layer");
        });
    }

    private Tensor full(String name) {
        return weights.get(name).to(DType.F32);
    }

    /** A product in 16 bits. */
    private Tensor half(Tensor x, String name) {
        try (var _ = Autocast.enableHalf()) {
            return F.linear(x.half(), weights.get(name), null).to(DType.F32);
        }
    }

    private Tensor dense(Tensor x, String name) {
        return F.linear(x, full(name + ".weight"), full(name + ".bias"));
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

    /** Begins to read the network while the GPU still does something else. */
    void readAhead() {
        weights.readAhead();
    }

    void release() {
        weights.release();
    }
}

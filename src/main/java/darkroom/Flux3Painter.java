package darkroom;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;

/**
 * The image transformer of FLUX.3 Image klein. The words, the noisy picture and an earlier picture first have five layers each for themselves, then 28 in
 * common. Its patches are those of {@link Painter}. It is told not only how noisy the picture is, but also how noisy it will be after this look.
 */
final class Flux3Painter {

    /** Numbers for each word: what the reader thinks after eight of its layers. */
    static final int THOUGHTS = 8 * 2560;
    static final int STEPS = Integer.getInteger("flux3.steps", 8);
    private static final int WIDTH = 3072;
    private static final int HEADS = 24;
    private static final int ALONE = 5;
    private static final int TOGETHER = 28;
    private static final double SHIFT = 6.93;

    private final Weights weights;
    private final Map<List<Object>, Tensor[]> turns = new HashMap<>();

    Flux3Painter(Path weights) throws IOException {
        this.weights = new Weights(weights, DType.BF16);
        var layers = new ArrayList<String>();
        for (Kind kind : Kind.values()) {
            for (int i = 0; i < ALONE; i++) {
                layers.add(kind.layer(i));
            }
        }
        for (int i = 0; i < TOGETHER; i++) {
            layers.add(together(i));
        }
        var names = new ArrayList<>(List.of("txt_in.weight"));
        for (String layer : layers) {
            for (String part : new String[] {"q_proj", "k_proj", "v_proj", "attn_out", "mlp_in", "mlp_out"}) {
                names.add(layer + part + ".weight");
            }
        }
        this.weights.prepare(names);
    }

    /** What the painter looks at, in this order. */
    private enum Kind {

        WORDS("txt", "txt_mode_blocks."), PICTURE("image", "content_mode_blocks.image."), EARLIER("image_cond", "content_mode_blocks.image_cond.");

        private final String name;
        private final String layers;

        Kind(String name, String layers) {
            this.name = name;
            this.layers = layers;
        }

        String layer(int i) {
            return layers + i + ".";
        }
    }

    private static String together(int i) {
        return "single_blocks." + i + ".";
    }

    /** Some rows of one kind: where they are, and the time as this kind is told it. */
    private record Part(Kind kind, Tensor x, Tensor[] turn, Tensor time) {
    }

    /** Noise levels from 1 to 0. */
    static float[] levels(int steps) {
        var levels = new float[steps + 1];
        for (int i = 0; i < steps; i++) {
            double s = 1 - (double) i / steps;
            levels[i] = (float) (SHIFT * s / (1 + (SHIFT - 1) * s));
        }
        return levels;
    }

    /**
     * One look at the picture [1, rows * cols, 128]; the result has the same shape.
     *
     * @param earlier a picture to change, of any shape, or null
     * @param prompt  [1, words, {@link #THOUGHTS}]
     */
    Tensor look(Tensor noisy, Frame frame, Tensor earlier, Frame before, Tensor prompt, float level, float next) {
        int words = prompt.dim(1);
        Tensor[] ofWords = turns.computeIfAbsent(List.of(words), _ -> Painter.turns(words, 10_000, w -> new double[] {0, 0, 0, w}));
        Tensor[] ofPicture = turns(frame, 0);
        return Grad.inference(() -> {
            Tensor after = time(next, "ref_time_in");
            Tensor clean = time(0, "time_in").add(after).silu();
            Tensor now = time(level, "time_in").add(after).silu();
            var parts = new ArrayList<Part>();
            parts.add(alone(Kind.WORDS, weights.linear(prompt, "txt_in.weight"), ofWords, clean));
            parts.add(alone(Kind.PICTURE, dense(noisy, "emb_in.image"), ofPicture, now));
            if (earlier != null) {
                parts.add(alone(Kind.EARLIER, dense(earlier, "emb_in.image_cond"), turns(before, -1), clean));
            }
            Tensor x = together(parts).narrow(1, words, frame.patches());
            Tensor[] last = dense(now, "final_layer.image.adaLN_modulation.1").reshape(1, 1, 2 * WIDTH).chunk(2, 2);
            return dense(Painter.moved(x, last[0], last[1]), "final_layer.image.linear");
        });
    }

    /** The layers in which one kind sees only itself. */
    private Part alone(Kind kind, Tensor x, Tensor[] turn, Tensor time) {
        Tensor[] by = by("early_stream_modulations.", kind, time);
        for (int i = 0; i < ALONE; i++) {
            x = x.add(layer(Painter.moved(x, by[0], by[1]), kind.layer(i), turn).mul(by[2]));
        }
        return new Part(kind, x, turn, time);
    }

    /** The layers in which all see each other. */
    private Tensor together(List<Part> parts) {
        Tensor x = Tensor.cat(1, parts.stream().map(Part::x).toArray(Tensor[]::new));
        var turn = new Tensor[2];
        for (int i = 0; i < 2; i++) {
            int which = i;
            turn[i] = Tensor.cat(1, parts.stream().map(p -> p.turn()[which]).toArray(Tensor[]::new));
        }
        var by = parts.stream().map(p -> by("single_stream_modulations.", p.kind(), p.time())).toList();
        for (int i = 0; i < TOGETHER; i++) {
            var moved = new Tensor[parts.size()];
            for (int p = 0, from = 0; p < moved.length; from += parts.get(p++).x().dim(1)) {
                moved[p] = Painter.moved(x.narrow(1, from, parts.get(p).x().dim(1)), by.get(p)[0], by.get(p)[1]);
            }
            Tensor out = layer(Tensor.cat(1, moved), together(i), turn);
            for (int p = 0, from = 0; p < moved.length; from += parts.get(p++).x().dim(1)) {
                moved[p] = out.narrow(1, from, parts.get(p).x().dim(1)).mul(by.get(p)[2]);
            }
            x = x.add(Tensor.cat(1, moved));
        }
        return x;
    }

    /** What the heads see, and what each row thinks for itself. */
    private Tensor layer(Tensor x, String at, Tensor[] turn) {
        Tensor q = Kernels.turned(weights.linear(x, at + "q_proj.weight"), 0, scale(at, "query"), turn[0], turn[1], HEADS);
        Tensor k = Kernels.turned(weights.linear(x, at + "k_proj.weight"), 0, scale(at, "key"), turn[0], turn[1], HEADS);
        Tensor v = Kernels.columns(weights.linear(x, at + "v_proj.weight"), 0, HEADS);
        Tensor seen = weights.linear(Painter.seen(q, k, v).toFloat().reshape(1, x.dim(1), WIDTH), at + "attn_out.weight");
        return seen.add(weights.linear(Painter.gated(weights.linear(x, at + "mlp_in.weight")), at + "mlp_out.weight"));
    }

    private Tensor scale(String at, String which) {
        return weights.get(at + "norm." + which + "_norm.scale");
    }

    /** Shift, scale and gate. */
    private Tensor[] by(String set, Kind kind, Tensor time) {
        return dense(time, set + kind.name + ".lin").reshape(1, 1, 3 * WIDTH).chunk(3, 2);
    }

    private Tensor time(float level, String name) {
        return dense(dense(Painter.clock(level), name + ".in_layer").silu(), name + ".out_layer");
    }

    private Tensor dense(Tensor x, String name) {
        return F.linear(x, weights.get(name + ".weight").to(DType.F32), null);
    }

    /** Rows and columns count half; the last number tells an earlier picture from the noisy one. */
    private Tensor[] turns(Frame frame, int which) {
        return turns.computeIfAbsent(Arrays.asList(frame, which), _ -> Painter.turns(frame.patches(), 10_000, p -> new double[] {0, 0.5 * (p / frame.cols()), 0.5 * (p % frame.cols()), which}));
    }

    void release() {
        weights.release();
    }
}

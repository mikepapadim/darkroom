package darkroom;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import ai.beestream.jitnn.Autocast;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.ops.FlashAttention;

/**
 * The image transformer of FLUX.3 Image klein. The words, the noisy picture and an earlier picture first have five layers each for themselves, then 28 in
 * common. Its patches are those of {@link Painter}. It is told not only how noisy the picture is, but also how noisy it will be after this look.
 */
final class Flux3Painter {

    /** Numbers for each word: what the reader thinks after eight of its layers. */
    static final int THOUGHTS = 8 * 2560;
    /** From 8 to 16 steps pictures hardly change; with 6, things appear that do not belong there. */
    static final int STEPS = 8;
    private static final int WIDTH = 3072;
    private static final int HEADS = 24;
    private static final int ALONE = 5;
    private static final int TOGETHER = 28;
    private static final double SHIFT = 6.93;

    private final Weights weights;
    private final Map<List<Object>, Tensor[]> turns = new HashMap<>();

    Flux3Painter(Path weights) throws IOException {
        this.weights = new Weights(weights, DType.BF16);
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

    /** Some rows of one kind: where they are, and the noise level as this kind is told it. */
    private record Part(Kind kind, Tensor x, Tensor[] turn, float level) {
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
            var parts = new ArrayList<Part>();
            parts.add(alone(Kind.WORDS, weights.linear(prompt, "txt_in.weight"), ofWords, 0, next));
            parts.add(alone(Kind.PICTURE, dense(noisy, "emb_in.image"), ofPicture, level, next));
            if (earlier != null) {
                parts.add(alone(Kind.EARLIER, dense(earlier, "emb_in.image_cond"), turns(before, -1), 0, next));
            }
            Tensor x = together(parts, next).narrow(1, words, frame.patches());
            Tensor[] last = told(level, next, "final_layer.image.adaLN_modulation.1").reshape(1, 1, 2 * WIDTH).chunk(2, 2);
            return dense(Painter.moved(x, last[0], last[1]), "final_layer.image.linear");
        });
    }

    /** The layers in which one kind sees only itself. */
    private Part alone(Kind kind, Tensor x, Tensor[] turn, float level, float next) {
        Tensor by = by("early_stream_modulations.", kind, level, next);
        for (int i = 0; i < ALONE; i++) {
            x = layer(x, by, kind.layer(i), turn, x.dim(1), x.dim(1));
        }
        return new Part(kind, x, turn, level);
    }

    /** The layers in which all see each other. */
    private Tensor together(List<Part> parts, float next) {
        Tensor x = joined(parts, Part::x);
        Tensor[] turn = {joined(parts, p -> p.turn()[0]), joined(parts, p -> p.turn()[1])};
        Tensor by = joined(parts, p -> by("single_stream_modulations.", p.kind(), p.level(), next));
        int second = parts.get(0).x().dim(1);
        int third = second + parts.get(1).x().dim(1);
        for (int i = 0; i < TOGETHER; i++) {
            x = layer(x, by, together(i), turn, second, third);
        }
        return x;
    }

    private static Tensor joined(List<Part> parts, Function<Part, Tensor> what) {
        return Tensor.cat(1, parts.stream().map(what).toArray(Tensor[]::new));
    }

    /** What the heads see, and what each row thinks for itself. The second and the third part begin at these rows. */
    private Tensor layer(Tensor x, Tensor by, String at, Tensor[] turn, int second, int third) {
        Tensor half = by.half();
        Tensor asked = Flux3Layer.ask(x, half, weight(at + "q_proj"), weight(at + "k_proj"), weight(at + "v_proj"), weights.get(at + "norm.query_norm.scale"), weights.get(at + "norm.key_norm.scale"),
                turn[0], turn[1], second, third);
        return Flux3Layer.answer(x, half, seen(asked), weight(at + "attn_out"), weight(at + "mlp_in"), weight(at + "mlp_out"), second, third);
    }

    private static Tensor seen(Tensor asked) {
        if (JitnnRuntime.onMetal()) {
            return Metal.packedAttention(asked).half();
        }
        try (var _ = Autocast.enableHalf()) {
            return FlashAttention.packed(asked, HEADS, null, false, (float) (1 / Math.sqrt(WIDTH / HEADS)));
        }
    }

    private Tensor weight(String name) {
        return weights.get(name + ".weight");
    }

    /** Shift, scale and gate, a row each. */
    private Tensor by(String set, Kind kind, float level, float next) {
        return told(level, next, set + kind.name + ".lin").reshape(1, 3, WIDTH);
    }

    private final Map<List<Object>, float[]> told = new HashMap<>();

    /** What a layer says that only knows the noise levels of this step. Every picture has the same few. */
    private Tensor told(float level, float next, String name) {
        float[] numbers = told.computeIfAbsent(List.of(name, level, next), _ -> {
            float[] time = time(level, "time_in");
            float[] after = time(next, "ref_time_in");
            for (int i = 0; i < time.length; i++) {
                time[i] += after[i];
            }
            return weights.row(Painter.silu(time), name);
        });
        return Tensor.of(numbers, 1, numbers.length);
    }

    private float[] time(float level, String name) {
        return weights.row(Painter.silu(weights.row(Painter.clock(level), name + ".in_layer")), name + ".out_layer");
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

package darkroom;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.IntFunction;

import ai.beestream.jitnn.Autocast;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/**
 * The image transformer of FLUX.2 klein 4B. It looks at a noisy picture and at the prompt, and says
 * in which direction the clean picture lies. A picture is a grid of patches of 16 x 16 pixels, with
 * 128 numbers each.
 */
final class Painter {

    static final int CHANNELS = 128;
    private static final int WIDTH = 3072;
    private static final int HEADS = 24;
    private static final int HEAD = 128;
    private static final int INNER = 3 * WIDTH;
    private static final int DOUBLE = 5;
    private static final int SINGLE = 20;
    private static final int TEXT = PromptReader.LENGTH;

    private static final int AT_ONCE = Integer.getInteger("at.once", 2304);

    /** On CUDA, one kernel does what several small ones would, each of which reads and writes the whole table. -Dfused=false for the small ones. */
    private static final boolean FUSED = JitnnRuntime.onCuda() && !"false".equals(System.getProperty("fused"));

    private final Weights weights;

    Painter(Path weights) throws IOException {
        this.weights = new Weights(weights, DType.valueOf(System.getProperty("products", "BF16"))); // the model was published in BF16
        var names = new ArrayList<String>();
        for (int i = 0; i < DOUBLE; i++) {
            for (String part : new String[] {"img_attn.qkv", "img_attn.proj", "img_mlp.0", "img_mlp.2", "txt_attn.qkv", "txt_attn.proj", "txt_mlp.0", "txt_mlp.2"}) {
                names.add("double_blocks." + i + "." + part + ".weight");
            }
        }
        for (int i = 0; i < SINGLE; i++) {
            names.add("single_blocks." + i + ".linear1.weight");
            names.add("single_blocks." + i + ".linear2.weight");
        }
        this.weights.prepare(names);
    }

    /** Noise levels from 1 to 0. Larger pictures spend more of their steps on the rough shapes. */
    static float[] levels(int steps, int patches) {
        double many = 0.00016927 * patches + 0.45666666;
        double few = 8.73809524e-05 * patches + 1.89833333;
        double slope = (many - few) / 190;
        double mu = patches > 4300 ? many : slope * steps + many - 200 * slope;
        float[] levels = new float[steps + 1];
        for (int i = 0; i < steps; i++) {
            double s = 1 - (double) i / steps;
            levels[i] = (float) (Math.exp(mu) / (Math.exp(mu) + 1 / s - 1));
        }
        return levels;
    }

    Tensor look(Tensor picture, Frame frame, Tensor prompt, float level) {
        return look(picture, frame, null, null, prompt, level);
    }

    /**
     * One look at the picture [1, rows * cols, 128]; the result has the same shape. With an earlier picture, of any shape and size, the prompt
     * says what to change in it: the painter sees its patches too, as if from another time.
     */
    Tensor look(Tensor noisy, Frame frame, Tensor earlier, Frame before, Tensor prompt, float level) {
        int wanted = frame.patches();
        int patches = wanted + (before == null ? 0 : before.patches());
        Tensor picture = earlier == null ? noisy : Tensor.cat(1, noisy, earlier);
        Tensor[] turn = turns(frame, before);
        return Grad.inference(() -> {
            Tensor[] forPicture = told(level, "double_stream_modulation_img.lin");
            Tensor[] forText = told(level, "double_stream_modulation_txt.lin");
            Tensor[] forBoth = told(level, "single_stream_modulation.lin");

            Tensor x = dense(picture, "img_in");
            Tensor text = dense(prompt, "txt_in");
            for (int i = 0; i < DOUBLE; i++) {
                String at = "double_blocks." + i + ".";
                if (FUSED) {
                    Tensor ofPicture = linear(moved(x, forPicture[0], forPicture[1]), at + "img_attn.qkv");
                    Tensor ofText = linear(moved(text, forText[0], forText[1]), at + "txt_attn.qkv");
                    Tensor seen = seen(turned(ofText, ofPicture, 0, at, turn), turned(ofText, ofPicture, 1, at, turn), Kernels.columns(ofText, ofPicture, 2 * WIDTH, HEADS))
                            .toFloat().reshape(1, TEXT + patches, WIDTH);
                    x = x.add(linear(seen.narrow(1, TEXT, patches), at + "img_attn.proj").mul(forPicture[2]));
                    text = text.add(linear(seen.narrow(1, 0, TEXT), at + "txt_attn.proj").mul(forText[2]));
                    x = x.add(inParts(moved(x, forPicture[3], forPicture[4]), part -> think(part, at + "img_mlp.")).mul(forPicture[5]));
                    text = text.add(think(moved(text, forText[3], forText[4]), at + "txt_mlp.").mul(forText[5]));
                    continue;
                }
                Tensor[] a = questions(moved(x, forPicture[0], forPicture[1]), at + "img_attn.");
                Tensor[] b = questions(moved(text, forText[0], forText[1]), at + "txt_attn.");
                Tensor seen = attention(Tensor.cat(1, b[0], a[0]), Tensor.cat(1, b[1], a[1]), Tensor.cat(1, b[2], a[2]), turn);
                x = x.add(linear(seen.narrow(1, TEXT, patches), at + "img_attn.proj").mul(forPicture[2]));
                text = text.add(linear(seen.narrow(1, 0, TEXT), at + "txt_attn.proj").mul(forText[2]));
                x = x.add(inParts(moved(x, forPicture[3], forPicture[4]), part -> think(part, at + "img_mlp.")).mul(forPicture[5]));
                text = text.add(think(moved(text, forText[3], forText[4]), at + "txt_mlp.").mul(forText[5]));
            }
            x = Tensor.cat(1, text, x);
            for (int i = 0; i < SINGLE; i++) {
                String at = "single_blocks." + i + ".";
                if (JitnnRuntime.onMetal() && !tooWide(x.dim(1))) { // the kernels take what they need from the wide table
                    Tensor wide = linear(moved(x, forBoth[0], forBoth[1]), at + "linear1");
                    Tensor out = Metal.attentionBesideGated(wide, weights.get(at + "norm.query_norm.scale"), weights.get(at + "norm.key_norm.scale"), turn[0], turn[1], HEADS);
                    x = x.add(linear(out, at + "linear2").mul(forBoth[2]));
                    continue;
                }
                if (FUSED && !tooWide(x.dim(1))) {
                    Tensor wide = linear(moved(x, forBoth[0], forBoth[1]), at + "linear1");
                    Tensor seen = seen(turned(wide, 0, at, turn), turned(wide, 1, at, turn), Kernels.columns(wide, 2 * WIDTH, HEADS));
                    x = x.add(linear(Kernels.besideGated(seen, wide), at + "linear2").mul(forBoth[2]));
                    continue;
                }
                if (FUSED) {
                    x = x.add(single(moved(x, forBoth[0], forBoth[1]), at, turn).mul(forBoth[2]));
                    continue;
                }
                // questions, keys, values and the gated numbers, side by side
                Tensor both = inParts(moved(x, forBoth[0], forBoth[1]), part -> {
                    Tensor[] wide = linear(part, at + "linear1").split(2, 3 * WIDTH, 2 * INNER);
                    return Tensor.cat(2, wide[0], gated(wide[1]));
                });
                Tensor[] a = split(both.narrow(2, 0, 3 * WIDTH), at + "norm.");
                Tensor out = Tensor.cat(2, attention(a[0], a[1], a[2], turn), both.narrow(2, 3 * WIDTH, INNER));
                x = x.add(linear(out, at + "linear2").mul(forBoth[2]));
            }
            Tensor[] last = told(level, "final_layer.adaLN_modulation.1");
            return dense(moved(x.narrow(1, TEXT, wanted), last[0], last[1]), "final_layer.linear");
        });
    }

    /**
     * A single block for more words and patches than fit at once. The wide table exists for some of them at a time, and what is kept of it is in 16 bits:
     * a picture of 1024 x 1024 beside an earlier one would take 1.4 GB for its tables otherwise.
     */
    private Tensor single(Tensor x, String at, Tensor[] turn) {
        int words = x.dim(1);
        int parts = Math.ceilDiv(words, AT_ONCE);
        var kept = new Tensor[4][parts]; // questions, keys, values and the gated numbers
        for (int i = 0; i < parts; i++) {
            int from = i * AT_ONCE;
            int count = Math.min(AT_ONCE, words - from);
            Tensor wide = linear(x.narrow(1, from, count), at + "linear1");
            var here = new Tensor[] {turn[0].narrow(1, from, count), turn[1].narrow(1, from, count)};
            kept[0][i] = turned(wide, 0, at, here);
            kept[1][i] = turned(wide, 1, at, here);
            kept[2][i] = Kernels.columns(wide, 2 * WIDTH, HEADS);
            kept[3][i] = gated(wide.narrow(2, 3 * WIDTH, 2 * INNER)).half();
        }
        Tensor seen = seen(Kernels.joined(kept[0]), Kernels.joined(kept[1]), Kernels.joined(kept[2]));
        var out = new Tensor[parts];
        for (int i = 0; i < parts; i++) {
            out[i] = linear(Kernels.beside(seen, kept[3][i], i * AT_ONCE), at + "linear2");
        }
        return Tensor.cat(1, out);
    }

    /** Works on some words or patches at a time, since the layers inside are up to nine times wider than what goes in and out. */
    private static Tensor inParts(Tensor x, java.util.function.UnaryOperator<Tensor> work) {
        int words = x.dim(1);
        if (!tooWide(words)) {
            return work.apply(x);
        }
        var parts = new Tensor[Math.ceilDiv(words, AT_ONCE)];
        for (int i = 0; i < parts.length; i++) {
            parts[i] = work.apply(x.narrow(1, i * AT_ONCE, Math.min(AT_ONCE, words - i * AT_ONCE)));
        }
        return Tensor.cat(1, parts);
    }

    /** There is enough memory for one picture of 1024 x 1024 at once. */
    private static boolean tooWide(int words) {
        return words > 2 * AT_ONCE + TEXT;
    }

    private Tensor[] questions(Tensor x, String at) {
        return split(linear(x, at + "qkv"), at + "norm.");
    }

    /** Query, key and value [1, words, heads, 128]; the first two are normalised. */
    private Tensor[] split(Tensor qkv, String norm) {
        Tensor[] parts = qkv.chunk(3, 2);
        for (int i = 0; i < 3; i++) {
            parts[i] = parts[i].reshape(1, qkv.dim(1), HEADS, HEAD);
        }
        parts[0] = F.rmsNorm(parts[0], weights.get(norm + "query_norm.scale"), 1e-6f);
        parts[1] = F.rmsNorm(parts[1], weights.get(norm + "key_norm.scale"), 1e-6f);
        return parts;
    }

    private static Tensor attention(Tensor q, Tensor k, Tensor v, Tensor[] turn) {
        if (JitnnRuntime.onMetal()) {
            return Metal.attention(q, k, v, turn[0], turn[1]).reshape(1, q.dim(1), WIDTH);
        }
        Tensor turnedQ = turned(q, turn);
        Tensor turnedK = turned(k, turn);
        // in 16 bits, attention runs on the tensor cores: 18 s of a step of 20 s went here
        try (var _ = Autocast.enableHalf()) {
            Tensor seen = F.scaledDotProductAttentionBTHD(turnedQ.half(), turnedK.half(), v.half(), null, false, -1);
            return seen.toFloat().reshape(1, q.dim(1), WIDTH);
        }
    }

    /** Questions (0) or keys (1) out of a table that has them side by side, ready for {@link #seen}. */
    private Tensor turned(Tensor wide, int which, String at, Tensor[] turn) {
        return Kernels.turned(wide, which * WIDTH, scale(at + "norm.", which), turn[0], turn[1], HEADS);
    }

    /** The same, with the words of the prompt above the patches of the picture. */
    private Tensor turned(Tensor ofText, Tensor ofPicture, int which, String at, Tensor[] turn) {
        return Kernels.turned(ofText, ofPicture, which * WIDTH, scale(at + "txt_attn.norm.", which), scale(at + "img_attn.norm.", which), turn[0], turn[1], HEADS);
    }

    private Tensor scale(String norm, int which) {
        return weights.get(norm + (which == 0 ? "query" : "key") + "_norm.scale").to(DType.F32);
    }

    static Tensor seen(Tensor q, Tensor k, Tensor v) {
        try (var _ = Autocast.enableHalf()) {
            return F.scaledDotProductAttentionBTHD(q, k, v, null, false, -1);
        }
    }

    private Tensor think(Tensor x, String at) {
        return linear(gated(linear(x, at + "0")), at + "2");
    }

    static Tensor gated(Tensor x) {
        if (JitnnRuntime.onMetal()) {
            return Metal.gated(x);
        }
        Tensor[] halves = x.chunk(2, 2);
        return halves[0].silu().mul(halves[1]);
    }

    static Tensor moved(Tensor x, Tensor shift, Tensor scale) {
        return F.layerNorm(x, Tensor.ones(WIDTH), null, 1e-6f).mul(scale.add(1)).add(shift);
    }

    /** Neighbouring pairs of numbers are turned by an angle that depends on where the patch is. */
    private static Tensor turned(Tensor x, Tensor[] turn) {
        int words = x.dim(1);
        Tensor[] pair = x.reshape(1, words, HEADS, HEAD / 2, 2).chunk(2, 4);
        Tensor a = pair[0];
        Tensor b = pair[1];
        return Tensor.cat(4, a.mul(turn[0]).sub(b.mul(turn[1])), a.mul(turn[1]).add(b.mul(turn[0]))).reshape(1, words, HEADS, HEAD);
    }

    private final Map<List<Frame>, Tensor[]> turns = new HashMap<>();

    /** Cosine and sine for each word and patch: 16 angles each for time (10 for the earlier picture), row, column and place in the text. */
    private Tensor[] turns(Frame frame, Frame before) {
        return turns.computeIfAbsent(Arrays.asList(frame, before), _ -> {
            int one = frame.patches();
            int words = TEXT + one + (before == null ? 0 : before.patches());
            return turns(words, 2000, w -> {
                boolean earlier = w >= TEXT + one;
                int patch = earlier ? w - TEXT - one : w - TEXT;
                int across = (earlier ? before : frame).cols();
                return new double[] {earlier ? 10 : 0, patch < 0 ? 0 : patch / across, patch < 0 ? 0 : patch % across, patch < 0 ? w : 0};
            });
        });
    }

    /** Cosine and sine of 16 angles for each of the four numbers that say where a word or patch is. */
    static Tensor[] turns(int words, double base, IntFunction<double[]> place) {
        float[] cos = new float[words * 64];
        float[] sin = new float[words * 64];
        for (int w = 0; w < words; w++) {
            double[] at = place.apply(w);
            for (int i = 0; i < 64; i++) {
                double angle = at[i / 16] * Math.pow(base, -(i % 16) / 16.0);
                cos[w * 64 + i] = (float) Math.cos(angle);
                sin[w * 64 + i] = (float) Math.sin(angle);
            }
        }
        return new Tensor[] {Tensor.persistent(Tensor.of(cos, 1, words, 1, 64, 1)), Tensor.persistent(Tensor.of(sin, 1, words, 1, 64, 1))};
    }

    private final Map<List<Object>, float[]> told = new HashMap<>();

    /** Shifts, scales and gates: all that these layers know is the noise level, and every picture has the same few. */
    private Tensor[] told(float level, String name) {
        float[] numbers = told.computeIfAbsent(List.of(name, level), _ -> {
            float[] time = weights.row(silu(weights.row(clock(level), "time_in.in_layer")), "time_in.out_layer");
            return weights.row(silu(time), name);
        });
        return Tensor.of(numbers, 1, 1, numbers.length).chunk(numbers.length / WIDTH, 2);
    }

    static float[] silu(float[] x) {
        var y = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            y[i] = (float) (x[i] / (1 + Math.exp(-x[i])));
        }
        return y;
    }

    static float[] clock(float level) {
        float[] waves = new float[256];
        for (int i = 0; i < 128; i++) {
            double angle = level * 1000.0 * Math.exp(-Math.log(10000) * i / 128);
            waves[i] = (float) Math.cos(angle);
            waves[128 + i] = (float) Math.sin(angle);
        }
        return waves;
    }

    private Tensor linear(Tensor x, String name) {
        return weights.linear(x, name + ".weight");
    }

    /** The few layers that the file keeps in 16 bits. */
    private Tensor dense(Tensor x, String name) {
        return F.linear(x, weights.get(name + ".weight").to(DType.F32), null);
    }

    void release() {
        weights.release();
    }
}

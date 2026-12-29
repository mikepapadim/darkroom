package darkroom;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.UnaryOperator;

import ai.beestream.jitnn.Autocast;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.io.SafeTensors;
import uk.ac.manchester.tornado.api.types.arrays.ShortArray;

/**
 * The image transformer of MOSS-Image, 5 billion numbers in 42 layers that all look alike. It makes the same kind of patches as FLUX.2, so
 * {@link Developer} develops them. A small addition to its weights (a LoRA) lets it paint in four steps instead of fifty.
 */
final class MossPainter {

    private static final int WIDTH = 3072;
    private static final int HEADS = 24;
    private static final int HEAD = 128;
    private static final int LAYERS = 42;
    private static final int AT_ONCE = Integer.getInteger("at.once", 1536);

    private final DType products;
    private final Weights weights;
    private final Map<String, Tensor> steps = new HashMap<>();
    private final java.util.Set<String> gentle = new java.util.HashSet<>();

    /** @param fourSteps the LoRA, or null for the network as it was published */
    MossPainter(Path weights, Path fourSteps) throws IOException {
        this.products = DType.valueOf(System.getProperty("products", "BF16"));
        this.weights = new Weights(weights, products);
        for (int i = 0; i < LAYERS && JitnnRuntime.onMetal(); i++) { // now, since reading numbers ends a pass that is being recorded
            if (gentle("layers." + i + ".")) {
                gentle.add("layers." + i + ".");
            }
        }
        if (fourSteps != null) {
            for (var entry : SafeTensors.readHeader(fourSteps).entries().entrySet()) {
                if (entry.getKey().endsWith(".alpha")) {
                    continue; // as large as the rank, so the scale is 1
                }
                int[] dims = java.util.Arrays.stream(entry.getValue().shape()).mapToInt(Math::toIntExact).toArray();
                steps.put(entry.getKey().substring("diffusion_model.".length()), halved(floats(fourSteps, entry.getValue()), dims));
            }
        }
    }

    private static float[] floats(Path file, SafeTensors.Entry entry) throws IOException {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bytes = arena.allocate(entry.bytes(), 8);
            SafeTensors.read(file, entry, bytes);
            return bytes.toArray(ValueLayout.JAVA_FLOAT);
        }
    }

    /** In 16 bits, half the memory: the numbers were trained in 32. */
    private Tensor halved(float[] values, int[] dims) {
        if (products != DType.BF16) {
            return Tensor.persistent(Tensor.of(values, dims));
        }
        var bits = new ShortArray(values.length);
        for (int i = 0; i < values.length; i++) {
            int all = Float.floatToRawIntBits(values[i]);
            bits.set(i, (short) (all + 0x7fff + (all >> 16 & 1) >>> 16)); // to the nearest, ties to even
        }
        return Tensor.persistent(bits, DType.BF16, dims);
    }

    /** Noise levels from 1 to 0, on the grid of a thousand levels that the network was trained on. */
    static float[] levels(int steps) {
        float[] levels = new float[steps + 1];
        double lowest = 5.0 / 1004;
        for (int i = 0; i < steps; i++) {
            double even = steps == 1 ? 1 : 1 + (lowest - 1) * i / (steps - 1);
            levels[i] = (float) (Math.round(1000 * 5 * even / (1 + 4 * even)) / 1000.0);
        }
        return levels;
    }

    /** One look at the picture [1, rows * cols, 128], with the words [1, any, 4096]; the result has the shape of the picture. */
    Tensor look(Tensor picture, Frame frame, Tensor prompt, float level) {
        int patches = frame.patches();
        int words = prompt.dim(1);
        Tensor[] turn = turns(frame, words);
        Tensor[] turnOfWords = {turn[0].narrow(1, patches, words), turn[1].narrow(1, patches, words)};
        return Grad.inference(() -> {
            Tensor[] move = told(level, "shared_block_modulation");
            Tensor[] last = told(level, "video_head_modulation");

            Tensor text = biased(prompt, "text_embedder.proj");
            for (int i = 0; i < 2; i++) {
                String at = "text_embedder.blocks." + i + ".";
                Tensor[] a = biased(norm(text, at + "norm1"), at + "qkv").chunk(3, 2);
                text = text.add(biased(attention(a[0], a[1], a[2], at, turnOfWords), at + "proj"));
                Tensor y = norm(text, at + "norm2");
                text = text.add(biased(gated(biased(y, at + "ffn_up"), biased(y, at + "ffn_gate")), at + "ffn_down"));
            }
            Tensor x = Tensor.cat(1, dense(picture, "video_embedder"), text);
            for (int i = 0; i < LAYERS; i++) {
                String at = "layers." + i + ".";
                Tensor y = norm(x, at + "norm1").mul(move[1].add(1)).add(move[0]);
                Tensor seen = attention(linear(y, at + "proj.q"), linear(y, at + "proj.k"), linear(y, at + "proj.v"), at, turn);
                x = x.add(linear(seen, at + "proj.o").mul(move[2]));
                x = x.add(inParts(norm(x, at + "norm2").mul(move[4].add(1)).add(move[3]), part -> {
                    Tensor[] wide = linear(part, at + "proj.ffn_up_gate").chunk(2, 2);
                    return linear(gated(wide[0], wide[1]), at + "proj.ffn_down");
                }).mul(move[5]));
            }
            x = norm(x.narrow(1, 0, patches), "final_norm_video").mul(last[1].add(1)).add(last[0]);
            return F.linear(x, weights.get("final_linear_video.weight").to(DType.F32), null);
        });
    }

    /** Works on some patches at a time: inside, the numbers are five times wider than what goes in and out. */
    private static Tensor inParts(Tensor x, UnaryOperator<Tensor> work) {
        int words = x.dim(1);
        if (words <= AT_ONCE) {
            return work.apply(x);
        }
        var parts = new Tensor[Math.ceilDiv(words, AT_ONCE)];
        for (int i = 0; i < parts.length; i++) {
            parts[i] = work.apply(x.narrow(1, i * AT_ONCE, Math.min(AT_ONCE, words - i * AT_ONCE)));
        }
        return Tensor.cat(1, parts);
    }

    private Tensor norm(Tensor x, String name) {
        return F.rmsNorm(x, weights.get(name + ".weight"), 1e-6f);
    }

    /** Both sides bend, so that no number grows past 25 times 4. */
    private static Tensor gated(Tensor x, Tensor gate) {
        return gate.mul(0.25f).tanh().mul(4).mul(gate.sigmoid()).mul(x.mul(0.04f).tanh().mul(25));
    }

    private Tensor attention(Tensor q, Tensor k, Tensor v, String at, Tensor[] turn) {
        int words = q.dim(1);
        if (JitnnRuntime.onMetal() && words >= Metal.FEWEST && gentle.contains(at)) {
            return Metal.attentionInHalves(norm(q.reshape(1, words, HEADS, HEAD), at + "q_norm"), norm(k.reshape(1, words, HEADS, HEAD), at + "k_norm"), v.reshape(1, words, HEADS, HEAD), turn[0], turn[1])
                    .reshape(1, words, WIDTH);
        }
        Tensor a = turned(norm(q.reshape(1, words, HEADS, HEAD), at + "q_norm"), turn);
        Tensor b = turned(norm(k.reshape(1, words, HEADS, HEAD), at + "k_norm"), turn);
        try (var _ = Autocast.enableHalf()) {
            return F.scaledDotProductAttentionBTHD(a.half(), b.half(), v.reshape(1, words, HEADS, HEAD).half(), null, false, -1).toFloat().reshape(1, words, WIDTH);
        }
    }

    /**
     * Whether no score of a word can be so large that its exponential leaves 32 bits, which the attention in {@link Metal} does not guard against.
     * After their norms, a question and an answer are as long as their weights allow, so the weights tell.
     */
    private boolean gentle(String at) {
        float[] q = weights.get(at + "q_norm.weight").toFloatArray();
        float[] k = weights.get(at + "k_norm.weight").toFloatArray();
        float most = 0;
        for (int i = 0; i < HEAD / 2; i++) {
            most = Math.max(most, Math.max(Math.abs(q[i]), Math.abs(q[i + HEAD / 2])) * Math.max(Math.abs(k[i]), Math.abs(k[i + HEAD / 2])));
        }
        return most * Math.sqrt(HEAD) < 75;
    }

    /** The first half of the numbers and the second are turned together, by an angle that depends on where the patch or word is. */
    private static Tensor turned(Tensor x, Tensor[] turn) {
        Tensor[] half = x.chunk(2, 3);
        return Tensor.cat(3, half[0].mul(turn[0]).sub(half[1].mul(turn[1])), half[1].mul(turn[0]).add(half[0].mul(turn[1])));
    }

    private record Place(Frame frame, int words) {
    }

    private final Map<Place, Tensor[]> turns = new HashMap<>();

    /** Cosine and sine for each patch and word: 16 angles each for nothing, the place in the text, the row and the column. */
    private Tensor[] turns(Frame frame, int words) {
        if (turns.size() >= 8 && !turns.containsKey(new Place(frame, words))) {
            forgetTurns();
        }
        return turns.computeIfAbsent(new Place(frame, words), _ -> {
            int patches = frame.patches();
            float[] cos = new float[(patches + words) * HEAD / 2];
            float[] sin = new float[cos.length];
            for (int w = 0; w < patches + words; w++) {
                boolean patch = w < patches;
                double[] place = {0, patch ? words : w - patches, patch ? w / frame.cols() - (frame.rows() - 1) / 2.0 : 0, patch ? w % frame.cols() - (frame.cols() - 1) / 2.0 : 0};
                for (int i = 0; i < 64; i++) {
                    double angle = place[i / 16] * Math.pow(10000, -(i % 16) / 16.0);
                    cos[w * 64 + i] = (float) Math.cos(angle);
                    sin[w * 64 + i] = (float) Math.sin(angle);
                }
            }
            return new Tensor[] {Tensor.persistent(Tensor.of(cos, 1, patches + words, 1, 64)), Tensor.persistent(Tensor.of(sin, 1, patches + words, 1, 64))};
        });
    }

    private final Map<List<Object>, float[]> told = new HashMap<>();

    /** Shifts, scales and gates, which depend on nothing but the noise level. */
    private Tensor[] told(float level, String name) {
        float[] numbers = told.computeIfAbsent(List.of(name, level), _ ->
                weights.row(weights.row(Painter.silu(weights.row(clock(level), "time_embedding.0")), "time_embedding.2"), name));
        return Tensor.of(numbers, 1, 1, numbers.length).chunk(numbers.length / WIDTH, 2);
    }

    private static float[] clock(float level) {
        float[] waves = new float[256];
        for (int i = 0; i < 128; i++) {
            double angle = level * 1000.0 * Math.pow(10000, -i / 128.0);
            waves[i] = (float) Math.cos(angle);
            waves[128 + i] = (float) Math.sin(angle);
        }
        return waves;
    }

    private Tensor linear(Tensor x, String name) {
        Tensor y = weights.linear(x, name + ".weight").toFloat();
        Tensor down = steps.get(name + ".lora_down.weight");
        if (down == null) {
            return y;
        }
        if (JitnnRuntime.onMetal() && x.dim(1) >= Metal.FEWEST) {
            Tensor less = Metal.product(x.reshape(x.dim(1), x.dim(2)).half(), down.toFloat().half());
            return y.add(Metal.product(less.half(), steps.get(name + ".lora_up.weight").toFloat().half()).reshape(1, x.dim(1), y.dim(2)));
        }
        Tensor flat = x.reshape(x.dim(1), x.dim(2)).to(products);
        Tensor more = flat.matmul(down.to(products), false, true).matmul(steps.get(name + ".lora_up.weight").to(products), false, true);
        return y.add(more.toFloat().reshape(1, x.dim(1), y.dim(2)));
    }

    private Tensor biased(Tensor x, String name) {
        return weights.linear(x, name + ".weight").toFloat().add(weights.get(name + ".bias"));
    }

    /** The few layers that the file keeps in 16 bits. */
    private Tensor dense(Tensor x, String name) {
        return F.linear(x, weights.get(name + ".weight").to(DType.F32), weights.get(name + ".bias"));
    }

    void release() {
        weights.release();
        steps.values().forEach(Tensor::release);
        steps.clear();
        forgetTurns();
    }

    private void forgetTurns() {
        turns.values().forEach(turn -> {
            turn[0].release();
            turn[1].release();
        });
        turns.clear();
    }
}

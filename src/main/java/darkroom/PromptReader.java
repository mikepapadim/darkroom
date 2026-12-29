package darkroom;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.text.Tokenizer;
import ai.beestream.jitnn.ops.Gguf;

/** Reads a prompt with a language model of the Qwen3 family. The painter wants what it thinks after some of its layers. */
final class PromptReader {

    static final int LENGTH = 512;

    /**
     * What the readers differ in.
     *
     * @param layers  how many layers are used
     * @param every   a thought is kept after each so many layers
     * @param base    of the rotation that tells the places of the words
     * @param answer  how the answer begins, which is never written
     * @param rows    the prompt is filled up with padding to a multiple of so many words
     * @param padding whether all the padding stands at place 1, instead of going on after the words
     */
    enum Kind {
        /** Qwen3 4B, for FLUX.2. */
        QWEN3(27, 9, 1e6, "<think>\n\n</think>\n\n", LENGTH, false),
        /** The part for text of Qwen3-VL 4B, for FLUX.3. */
        QWEN3_VL(32, 4, 5e6, "", 80, true);

        private final int layers;
        private final int every;
        private final double base;
        private final String answer;
        private final int rows;
        private final boolean padding;

        Kind(int layers, int every, double base, String answer, int rows, boolean padding) {
            this.layers = layers;
            this.every = every;
            this.base = base;
            this.answer = answer;
            this.rows = rows;
            this.padding = padding;
        }
    }

    private static final int HEADS = 32;
    private static final int GROUPS = 8;
    private static final int HEAD = 128;
    private static final int PAD = 151643;
    private static final float EPS = 1e-6f;

    private final Kind kind;
    private final Weights weights;
    private final Tokenizer tokenizer;

    PromptReader(Kind kind, Path weights, Path tokenizer) throws IOException {
        this.kind = kind;
        this.weights = new Weights(weights, DType.F32);
        var names = new ArrayList<String>();
        for (int layer = 0; layer < kind.layers; layer++) {
            for (String part : new String[] {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"}) {
                names.add("blk." + layer + "." + part + ".weight");
            }
        }
        this.weights.prepare(names);
        this.tokenizer = Tokenizer.load(tokenizer);
    }

    /** The prompt as a chat message, cut at {@link #LENGTH}. */
    int[] numbers(String prompt) {
        int[] ids = tokenizer.tokenize("<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n" + kind.answer);
        return ids.length > LENGTH ? Arrays.copyOf(ids, LENGTH) : ids;
    }

    /** [1, words, 2560 for each thought] */
    Tensor read(String prompt) {
        int[] words = numbers(prompt);
        int length = Math.ceilDiv(words.length, kind.rows) * kind.rows;
        int[] ids = Arrays.copyOf(words, length);
        Arrays.fill(ids, words.length, length, PAD);
        // a word sees itself and those before it; nobody looks at the padding
        float[] mask = new float[length * length];
        for (int row = 0; row < length; row++) {
            for (int col = 0; col < length; col++) {
                mask[row * length + col] = col <= row && col < words.length ? 0 : -1e9f;
            }
        }
        return Grad.inference(() -> {
            Tensor x = embed(ids);
            Tensor hidden = Tensor.of(mask, length, length);
            Tensor[] turn = turn(words.length, length);
            Tensor[] thoughts = new Tensor[kind.layers / kind.every];
            for (int layer = 0; layer < kind.layers; layer++) {
                x = layer(x, "blk." + layer + ".", hidden, turn);
                if ((layer + 1) % kind.every == 0) {
                    thoughts[layer / kind.every] = x;
                }
            }
            return Tensor.cat(2, thoughts);
        });
    }

    private Tensor embed(int[] ids) {
        float[] rows = weights.rows("token_embd.weight", ids);
        if (rows != null) {
            return Tensor.of(rows, 1, ids.length, rows.length / ids.length);
        }
        return F.embedding(Tensor.of(ids, 1, ids.length), Gguf.dequantize(weights.get("token_embd.weight")));
    }

    private Tensor layer(Tensor x, String at, Tensor mask, Tensor[] turn) {
        int length = x.dim(1);
        Tensor h = F.rmsNorm(x, weights.get(at + "attn_norm.weight"), EPS);
        Tensor q = heads(weights.linear(h, at + "attn_q.weight"), HEADS);
        Tensor k = heads(weights.linear(h, at + "attn_k.weight"), GROUPS);
        Tensor v = heads(weights.linear(h, at + "attn_v.weight"), GROUPS);
        q = turned(F.rmsNorm(q, weights.get(at + "attn_q_norm.weight"), EPS), turn);
        k = turned(F.rmsNorm(k, weights.get(at + "attn_k_norm.weight"), EPS), turn);
        Tensor seen = F.scaledDotProductAttention(q, k, v, mask, false, -1);
        x = x.add(weights.linear(seen.permute(0, 2, 1, 3).reshape(1, length, HEADS * HEAD), at + "attn_output.weight"));
        h = F.rmsNorm(x, weights.get(at + "ffn_norm.weight"), EPS);
        Tensor gate = weights.linear(h, at + "ffn_gate.weight").silu();
        return x.add(weights.linear(gate.mul(weights.linear(h, at + "ffn_up.weight")), at + "ffn_down.weight"));
    }

    /** Cosine and sine of the angles of each place. */
    private Tensor[] turn(int words, int length) {
        var cos = new float[length * HEAD / 2];
        var sin = new float[cos.length];
        for (int i = 0; i < cos.length; i++) {
            int row = i / (HEAD / 2);
            double angle = (row < words || !kind.padding ? row : 1) * Math.pow(kind.base, -(i % (HEAD / 2)) / (HEAD / 2.0));
            cos[i] = (float) Math.cos(angle);
            sin[i] = (float) Math.sin(angle);
        }
        return new Tensor[] {Tensor.of(cos, 1, 1, length, HEAD / 2), Tensor.of(sin, 1, 1, length, HEAD / 2)};
    }

    /** The first half of the numbers of a head and the second one are pairs. */
    private static Tensor turned(Tensor x, Tensor[] turn) {
        Tensor[] pair = x.chunk(2, 3);
        return Tensor.cat(3, pair[0].mul(turn[0]).sub(pair[1].mul(turn[1])), pair[1].mul(turn[0]).add(pair[0].mul(turn[1])));
    }

    private static Tensor heads(Tensor x, int heads) {
        return x.reshape(1, x.dim(1), heads, HEAD).permute(0, 2, 1, 3);
    }

    void release() {
        weights.release();
    }
}

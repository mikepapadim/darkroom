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

/** Reads a prompt with Qwen3 4B. The painter wants what the network thinks after layers 9, 18 and 27. */
final class PromptReader {

    static final int LENGTH = 512;
    private static final int LAYERS = 27;
    private static final int HEADS = 32;
    private static final int GROUPS = 8;
    private static final int HEAD = 128;
    private static final int PAD = 151643;
    private static final float EPS = 1e-6f;

    private final Weights weights;
    private final Tokenizer tokenizer;

    PromptReader(Path weights, Path tokenizer) throws IOException {
        this.weights = new Weights(weights, DType.F32);
        var names = new ArrayList<String>();
        for (int layer = 0; layer < LAYERS; layer++) {
            for (String part : new String[] {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"}) {
                names.add("blk." + layer + "." + part + ".weight");
            }
        }
        this.weights.prepare(names);
        this.tokenizer = Tokenizer.load(tokenizer);
    }

    /** The prompt as a chat message without thinking, cut at {@link #LENGTH}. */
    int[] numbers(String prompt) {
        int[] ids = tokenizer.tokenize("<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        return ids.length > LENGTH ? Arrays.copyOf(ids, LENGTH) : ids;
    }

    /** [1, 512, 7680] */
    Tensor read(String prompt) {
        int[] words = numbers(prompt);
        int[] ids = Arrays.copyOf(words, LENGTH);
        Arrays.fill(ids, words.length, LENGTH, PAD);
        // a word sees itself and those before it; nobody looks at the padding
        float[] mask = new float[LENGTH * LENGTH];
        for (int row = 0; row < LENGTH; row++) {
            for (int col = 0; col < LENGTH; col++) {
                mask[row * LENGTH + col] = col <= row && col < words.length ? 0 : -1e9f;
            }
        }
        return Grad.inference(() -> {
            Tensor x = embed(ids);
            Tensor hidden = Tensor.of(mask, LENGTH, LENGTH);
            Tensor[] thoughts = new Tensor[3];
            for (int layer = 0; layer < LAYERS; layer++) {
                x = layer(x, "blk." + layer + ".", hidden);
                if ((layer + 1) % 9 == 0) {
                    thoughts[layer / 9] = x;
                }
            }
            return Tensor.cat(2, thoughts);
        });
    }

    private Tensor embed(int[] ids) {
        float[] rows = weights.rows("token_embd.weight", ids);
        if (rows != null) {
            return Tensor.of(rows, 1, LENGTH, rows.length / LENGTH);
        }
        return F.embedding(Tensor.of(ids, 1, LENGTH), Gguf.dequantize(weights.get("token_embd.weight")));
    }

    private Tensor layer(Tensor x, String at, Tensor mask) {
        Tensor h = F.rmsNorm(x, weights.get(at + "attn_norm.weight"), EPS);
        Tensor q = heads(weights.linear(h, at + "attn_q.weight"), HEADS);
        Tensor k = heads(weights.linear(h, at + "attn_k.weight"), GROUPS);
        Tensor v = heads(weights.linear(h, at + "attn_v.weight"), GROUPS);
        q = F.rope(F.rmsNorm(q, weights.get(at + "attn_q_norm.weight"), EPS), 1_000_000, 0, false);
        k = F.rope(F.rmsNorm(k, weights.get(at + "attn_k_norm.weight"), EPS), 1_000_000, 0, false);
        Tensor seen = F.scaledDotProductAttention(q, k, v, mask, false, -1);
        x = x.add(weights.linear(seen.permute(0, 2, 1, 3).reshape(1, LENGTH, HEADS * HEAD), at + "attn_output.weight"));
        h = F.rmsNorm(x, weights.get(at + "ffn_norm.weight"), EPS);
        Tensor gate = weights.linear(h, at + "ffn_gate.weight").silu();
        return x.add(weights.linear(gate.mul(weights.linear(h, at + "ffn_up.weight")), at + "ffn_down.weight"));
    }

    private static Tensor heads(Tensor x, int heads) {
        return x.reshape(1, LENGTH, heads, HEAD).permute(0, 2, 1, 3);
    }

    void release() {
        weights.release();
    }
}

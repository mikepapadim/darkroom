package darkroom;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.gguf.GgufFile;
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

    private final GgufFile file;
    private final Tokenizer tokenizer;

    PromptReader(Path weights, Path tokenizer) throws IOException {
        this.file = GgufFile.open(weights);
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
        return F.embedding(Tensor.of(ids, 1, LENGTH), Gguf.dequantize(weight("token_embd.weight")));
    }

    private Tensor layer(Tensor x, String at, Tensor mask) {
        Tensor h = F.rmsNorm(x, weight(at + "attn_norm.weight"), EPS);
        Tensor q = heads(Gguf.linear(h, weight(at + "attn_q.weight"), null), HEADS);
        Tensor k = heads(Gguf.linear(h, weight(at + "attn_k.weight"), null), GROUPS);
        Tensor v = heads(Gguf.linear(h, weight(at + "attn_v.weight"), null), GROUPS);
        q = F.rope(F.rmsNorm(q, weight(at + "attn_q_norm.weight"), EPS), 1_000_000, 0, false);
        k = F.rope(F.rmsNorm(k, weight(at + "attn_k_norm.weight"), EPS), 1_000_000, 0, false);
        Tensor seen = F.scaledDotProductAttention(q, k, v, mask, false, -1);
        x = x.add(Gguf.linear(seen.permute(0, 2, 1, 3).reshape(1, LENGTH, HEADS * HEAD), weight(at + "attn_output.weight"), null));
        h = F.rmsNorm(x, weight(at + "ffn_norm.weight"), EPS);
        Tensor gate = Gguf.linear(h, weight(at + "ffn_gate.weight"), null).silu();
        return x.add(Gguf.linear(gate.mul(Gguf.linear(h, weight(at + "ffn_up.weight"), null)), weight(at + "ffn_down.weight"), null));
    }

    private static Tensor heads(Tensor x, int heads) {
        return x.reshape(1, LENGTH, heads, HEAD).permute(0, 2, 1, 3);
    }

    private final java.util.Map<String, Tensor> weights = new java.util.HashMap<>();

    private Tensor weight(String name) {
        return weights.computeIfAbsent(name, n -> {
            try {
                return file.tensor(n, true); // mapping needs a field that TornadoVM 8.3.1 no longer has
            } catch (IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
        });
    }
}

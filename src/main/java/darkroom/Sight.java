package darkroom;

import java.io.IOException;
import java.nio.file.Path;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;

/** Looks at a picture and says what is where: the vision transformer DINOv3 ViT-H+, 840 million numbers in 32 layers. */
final class Sight {

    static final int WIDTH = 1280;
    /** Rows that belong to no patch: one for the whole picture, and four to take notes. */
    static final int NOTES = 5;
    private static final int LAYERS = 32;
    private static final int PATCH = 16;
    private static final int PAIRS = Blocks.HEAD / 2;
    private static final float LEAST = 1e-5f;
    private static final float[] MEAN = {.485f, .456f, .406f};
    private static final float[] SPREAD = {.229f, .224f, .225f};

    private final Halves weights;

    Sight(Path file) throws IOException {
        weights = new Halves(file);
    }

    /** From colours [3, side, side] between 0 and 1 to [{@link #NOTES} + patches, {@link #WIDTH}]. */
    float[] look(float[] colours, int side) {
        int patches = side / PATCH * (side / PATCH);
        float[] first = new float[NOTES * WIDTH];
        System.arraycopy(weights.floats("embeddings.cls_token"), 0, first, 0, WIDTH);
        System.arraycopy(weights.floats("embeddings.register_tokens"), 0, first, WIDTH, 4 * WIDTH);
        Tensor cos = weights.keep("cos", () -> turns(side / PATCH, true));
        Tensor sin = weights.keep("sin", () -> turns(side / PATCH, false));
        float[] cut = patches(colours, side);
        var ones = new float[WIDTH];
        java.util.Arrays.fill(ones, 1);
        return Grad.inference(() -> {
            Tensor x = F.linear(Tensor.of(cut, 1, patches, 3 * PATCH * PATCH), weights.weight("embeddings.patch_embeddings.weight").to(DType.F32), weights.full(WIDTH, "embeddings.patch_embeddings.bias"));
            x = Tensor.cat(1, Tensor.of(first, 1, NOTES, WIDTH), x);
            for (int i = 0; i < LAYERS; i++) {
                String at = "layer." + i + ".";
                String ask = at + "attention.";
                Tensor by = weights.full(WIDTH, at + "norm1.bias", at + "norm1.weight", at + "layer_scale1.lambda1", at + "norm2.bias", at + "norm2.weight", at + "layer_scale2.lambda1");
                Tensor seen = Blocks.lookPlaced(x, by, weights.weight(ask + "q_proj.weight", ask + "k_proj.weight", ask + "v_proj.weight"),
                        weights.full(WIDTH, ask + "q_proj.bias", ask + "k_proj.bias", ask + "v_proj.bias"), cos, sin, NOTES, LEAST);
                x = Blocks.see(x, by, seen, weights.weight(ask + "o_proj.weight"), weights.full(WIDTH, ask + "o_proj.bias"), 0);
                x = Blocks.thinkGated(x, by, weights.weight(at + "mlp.gate_proj.weight", at + "mlp.up_proj.weight"), weights.full(4 * WIDTH, at + "mlp.gate_proj.bias", at + "mlp.up_proj.bias"),
                        weights.weight(at + "mlp.down_proj.weight"), weights.full(WIDTH, at + "mlp.down_proj.bias"), 3 * WIDTH, LEAST);
            }
            x = F.layerNorm(x, weights.full(WIDTH, "norm.weight"), weights.full(WIDTH, "norm.bias"), LEAST);
            return F.layerNorm(x, weights.keep("one", () -> ones), weights.keep("nothing", () -> new float[WIDTH]), LEAST);
        }).toFloatArray();
    }

    private static float[] patches(float[] colours, int side) {
        int across = side / PATCH;
        var cut = new float[colours.length];
        for (int i = 0; i < cut.length; i++) {
            int col = i % PATCH;
            int row = i / PATCH % PATCH;
            int colour = i / (PATCH * PATCH) % 3;
            int patch = i / (3 * PATCH * PATCH);
            cut[i] = (colours[(colour * side + patch / across * PATCH + row) * side + patch % across * PATCH + col] - MEAN[colour]) / SPREAD[colour];
        }
        return cut;
    }

    /** Cosine or sine for each patch: 16 angles for its row and 16 for its column, both counted from -1 to 1. */
    private static float[] turns(int side, boolean cosine) {
        var turns = new float[side * side * PAIRS];
        for (int i = 0; i < turns.length; i++) {
            int pair = i % PAIRS;
            int patch = i / PAIRS;
            double place = 2 * ((pair < PAIRS / 2 ? patch / side : patch % side) + .5) / side - 1;
            double angle = 2 * Math.PI * place / Math.pow(100, 2.0 * (pair % (PAIRS / 2)) / PAIRS);
            turns[i] = (float) (cosine ? Math.cos(angle) : Math.sin(angle));
        }
        return turns;
    }

    void release() {
        weights.release();
    }
}

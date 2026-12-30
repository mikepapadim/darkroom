package darkroom;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.Arrays;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;

/**
 * Turns noise into the idea of a thing in space, step by step, while it looks at a picture of it: the transformer of TripoSplat, 370 million numbers. The idea
 * is a table of {@link #ROWS} rows; {@link Caster} makes something to look at from it.
 */
final class Sculptor {

    static final int ROWS = 8192;
    static final int CHANNELS = 16;
    /** The numbers of a camera, which the network guesses along the way. They have a row of their own after the idea. */
    static final int CAMERA = 5;
    static final int STEPS = 20;
    static final int NUMBERS = ROWS * CHANNELS + CAMERA;
    private static final int WIDTH = 1024;
    private static final int HEADS = WIDTH / Blocks.HEAD;
    private static final int LAYERS = 24;
    private static final int BEFORE = 2;
    private static final double SHIFT = 3;
    /** How much further to go in the direction that the picture makes a difference. */
    private static final float STRENGTH = 3;
    private static final float LEAST = 1e-6f;
    /** For the norms that the network has no numbers for, or not in its layers. */
    private static final float LEAST_ELSEWHERE = 1e-5f;

    private final Halves weights;
    private Tensor withPicture;
    private Tensor without;
    private int all;

    Sculptor(Path file) throws IOException {
        weights = new Halves(file);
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
     * Shows it the picture.
     *
     * @param sight   what {@link Sight} said, [rows, 1280], after a norm
     * @param patches the picture as {@link Painter} sees it, [patches, 128]. They belong to the last rows of the first table
     */
    void show(float[] sight, float[] patches) {
        int rows = sight.length / Sight.WIDTH;
        var padded = new float[rows * Painter.CHANNELS];
        System.arraycopy(patches, 0, padded, padded.length - patches.length, patches.length);
        withPicture = seen(sight, padded, rows, 1);
        // without a picture all rows are zeros, and stay the same as each other in every layer: one is enough, if it counts as often
        without = seen(new float[Sight.WIDTH], new float[Painter.CHANNELS], 1, rows);
        all = rows;
    }

    private Tensor seen(float[] sight, float[] patches, int rows, int many) {
        // these two layers never hear of the noise, so once is enough
        return Tensor.persistent(Tensor.of(Grad.inference(() -> {
            Tensor x = dense(Tensor.of(sight, 1, rows, Sight.WIDTH), "cond_embedder").add(dense(Tensor.of(patches, 1, rows, Painter.CHANNELS), "cond_embedder2"));
            for (int i = 0; i < BEFORE; i++) {
                String at = "context_refiner." + i + ".";
                Tensor by = weights.keep(at + "by", () -> fixed(weights, at + "norm1", at + "norm2"));
                x = layer(x, by, at, "context_repo_layers." + i + ".", 0, many);
            }
            return x;
        }).toFloatArray(), 1, rows, WIDTH));
    }

    /** For a layer that is always moved in the same way: the numbers of its norms, and open gates. */
    static float[] fixed(Halves weights, String... norms) {
        var by = new float[3 * norms.length * WIDTH];
        Arrays.fill(by, 1);
        for (int i = 0; i < norms.length; i++) {
            if (weights.has(norms[i] + ".bias")) {
                System.arraycopy(weights.floats(norms[i] + ".bias"), 0, by, 3 * i * WIDTH, WIDTH);
                System.arraycopy(weights.floats(norms[i] + ".weight"), 0, by, (3 * i + 1) * WIDTH, WIDTH);
            } else {
                Arrays.fill(by, 3 * i * WIDTH, (3 * i + 1) * WIDTH, 0);
            }
        }
        return by;
    }

    /** One step: which way the numbers should go, from the idea and the camera one after the other. */
    float[] look(float[] noisy, float level) {
        float[] time = weights.row(Painter.silu(weights.row(clock(1000 * level, 10_000, 1), "t_embedder.mlp.0")), "t_embedder.mlp.2");
        float[] moves = weights.row(Painter.silu(time), "adaLN_modulation.1");
        float[] camera = weights.row(gelu(weights.row(Arrays.copyOfRange(noisy, ROWS * CHANNELS, NUMBERS), "cam_refiner.mlp.0")), "cam_refiner.mlp.2");
        var ways = new Tensor[4];
        Grad.inference(() -> {
            Tensor idea = dense(Tensor.of(Arrays.copyOf(noisy, ROWS * CHANNELS), 1, ROWS, CHANNELS), "input_layer").add(weights.keep("places", Sculptor::places).reshape(1, ROWS, WIDTH));
            for (int i = 0; i < BEFORE; i++) {
                idea = layer(idea, by(moves, "noise_refiner." + i + "."), "noise_refiner." + i + ".", "noise_repo_layers." + i + ".", 0, 1);
            }
            Tensor last = Tensor.of(last(time), 3 * WIDTH);
            for (int pass = 0; pass < 2; pass++) {
                Tensor picture = pass == 0 ? withPicture : without;
                Tensor x = Tensor.cat(1, idea, picture, Tensor.of(camera, 1, 1, WIDTH));
                for (int i = 0; i < LAYERS; i++) {
                    x = layer(x, by(moves, "blocks." + i + "."), "blocks." + i + ".", "repo_layers." + i + ".", ROWS, all / picture.dim(1));
                }
                ways[2 * pass] = Blocks.leave(x.narrow(1, 0, ROWS), last, weights.weight("out_layer.weight"), weights.full(CHANNELS, "out_layer.bias"), LEAST_ELSEWHERE);
                ways[2 * pass + 1] = Blocks.leave(x.narrow(1, x.dim(1) - 1, 1), last, weights.weight("cam_out_layer.weight"), weights.full(CAMERA, "cam_out_layer.bias"), LEAST_ELSEWHERE);
            }
            return ways[0];
        });
        var way = new float[NUMBERS];
        for (int part = 0; part < 2; part++) {
            float[] with = ways[part].toFloatArray();
            float[] plain = ways[2 + part].toFloatArray();
            for (int i = 0; i < with.length; i++) {
                way[part * ROWS * CHANNELS + i] = STRENGTH * with[i] - (STRENGTH - 1) * plain[i];
            }
        }
        return way;
    }

    /** @param one a row that stands for {@code many} */
    private Tensor layer(Tensor x, Tensor by, String at, String place, int one, int many) {
        Tensor norm = weights.full(WIDTH, place + "norm.bias", place + "norm.weight");
        Tensor where = Blocks.place(x, norm, weights.weight(place + "gate_map.weight", place + "content_map.weight"), weights.weight(place + "final_map.weight"), LEAST_ELSEWHERE);
        Tensor seen = Blocks.lookTurned(x, by, weights.weight(at + "attn.qkv.weight"), weights.full(3 * WIDTH, at + "attn.qkv.bias"), weights.full(WIDTH, at + "attn.q_norm.gamma"),
                weights.full(WIDTH, at + "attn.k_norm.gamma"), where, waves(place), LEAST, one, many);
        x = Blocks.see(x, by, seen, weights.weight(at + "attn.out.weight"), weights.full(WIDTH, at + "attn.out.bias"), 0);
        return Blocks.think(x, by, weights.weight(at + "mlp.mlp.0.weight"), weights.full(4 * WIDTH, at + "mlp.mlp.0.bias"), weights.weight(at + "mlp.mlp.2.weight"), weights.full(WIDTH, at + "mlp.mlp.2.bias"),
                3 * WIDTH, LEAST);
    }

    private Tensor waves(String place) {
        return weights.keep(place + "waves", () -> {
            var waves = new float[Blocks.HEAD / 2];
            int done = 0;
            for (int i = 0; i < 3; i++) {
                float[] some = weights.floats(place + "freqs_" + i);
                System.arraycopy(some, 0, waves, done, some.length);
                done += some.length;
            }
            return waves;
        });
    }

    /** What moves a layer: the same for all layers at this noise level, and a little that is its own. */
    private Tensor by(float[] moves, String at) {
        float[] own = weights.floats(at + "shift_table");
        var by = new float[moves.length];
        for (int i = 0; i < by.length; i++) {
            by[i] = moves[i] + own[i] + (i / WIDTH % 3 == 1 ? 1 : 0);
        }
        return Tensor.of(by, by.length);
    }

    private float[] last(float[] time) {
        float[] own = weights.floats("shift_table");
        var by = new float[3 * WIDTH];
        for (int i = 0; i < 2 * WIDTH; i++) {
            by[i] = own[i] + time[i % WIDTH] + i / WIDTH;
        }
        return by;
    }

    private Tensor dense(Tensor x, String name) {
        return F.linear(x, weights.weight(name + ".weight").to(DType.F32), weights.full(WIDTH, name + ".bias"));
    }

    /** 128 cosines and 128 sines of a number, in waves that get longer. */
    static float[] clock(double number, double longest, double times) {
        var waves = new float[256];
        for (int i = 0; i < 128; i++) {
            double angle = number * times * Math.pow(longest, -i / 128.0);
            waves[i] = (float) Math.cos(angle);
            waves[128 + i] = (float) Math.sin(angle);
        }
        return waves;
    }

    private static float[] gelu(float[] x) {
        var y = new float[x.length];
        for (int i = 0; i < y.length; i++) {
            y[i] = (float) (.5 * x[i] * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x[i] + .044715 * x[i] * x[i] * x[i]))));
        }
        return y;
    }

    /**
     * Each row of the idea has a place of its own in a cube, always the same: points that fill it evenly, which the network was trained with. They come from
     * a random generator of PyTorch, so they are in a file.
     */
    private static float[] places() {
        try (InputStream in = Sculptor.class.getResourceAsStream("/places.bin")) {
            var points = ByteBuffer.wrap(in.readAllBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            int waves = WIDTH / 6;
            var places = new float[ROWS * WIDTH];
            for (int i = 0; i < 3 * ROWS; i++) {
                for (int j = 0; j < waves; j++) {
                    double angle = 2 * Math.PI * points.get(i) * (float) Math.pow(2, j < 16 ? j : (j - 16) * 16.0 / (waves - 16));
                    int at = i / 3 * WIDTH + i % 3 * 2 * waves + j;
                    places[at] = (float) Math.sin(angle);
                    places[at + waves] = (float) Math.cos(angle);
                }
            }
            return places;
        } catch (IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }

    void release() {
        for (Tensor t : new Tensor[] {withPicture, without}) {
            if (t != null) {
                t.release();
            }
        }
        withPicture = null;
        without = null;
        weights.release();
    }
}

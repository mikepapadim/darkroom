package darkroom;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.SplittableRandom;
import java.util.stream.IntStream;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;

/**
 * Makes a thing of small soft spots of colour from the idea that {@link Sculptor} had: the decoder of TripoSplat, 290 million numbers. First it finds out
 * where the thing is: it cuts a cube into 8 parts and says how much of the thing is in each, then does the same with each part, 8 times. Then it makes 32
 * spots around each of the points that it found.
 */
final class Caster {

    /** So many points, and 32 spots for each. */
    static final int POINTS = 8192;
    static final int SPOTS = 32;
    /** The bytes of a spot in a file: where, how large, colour, and which way round. */
    static final int BYTES = 32;
    private static final int WIDTH = 1024;
    private static final int LEVELS = 8;
    private static final int CUTS = 4;
    private static final int LAYERS = 16;
    private static final int NUMBERS = 15 * SPOTS;
    private static final float LEAST = 1e-6f;
    private static final float LEAST_AT_THE_END = 1e-5f;

    private final Halves weights;

    Caster(Path file) throws IOException {
        weights = new Halves(file);
    }

    /** The whole way: a file of spots, those that cover most first. */
    byte[] cast(float[] idea, long seed) {
        float[] points = points(idea, new SplittableRandom(seed));
        return spots(points, around(points, idea));
    }

    /** Points in a cube from 0 to 1, more where more of the thing is. */
    float[] points(float[] idea, SplittableRandom random) {
        int[] cells = new int[3];
        int[] counts = {POINTS};
        for (int level = 1; level <= LEVELS; level++) {
            int parents = counts.length;
            float[] middles = new float[3 * POINTS]; // always as many rows, so that the GPU needs only one program
            for (int i = 0; i < 3 * parents; i++) {
                middles[i] = (cells[i] + .5f) / (1 << level - 1);
            }
            float[] shares = cut(middles, 1 << level, idea);
            int[] nextCells = new int[3 * POINTS];
            int[] nextCounts = new int[POINTS];
            int found = 0;
            for (int i = 0; i < parents; i++) {
                int[] some = share(Arrays.copyOfRange(shares, 8 * i, 8 * i + 8), counts[i], random.nextDouble());
                for (int child = 0; child < 8; child++) {
                    if (some[child] > 0) {
                        for (int axis = 0; axis < 3; axis++) {
                            nextCells[3 * found + axis] = 2 * cells[3 * i + axis] + (child >> axis & 1);
                        }
                        nextCounts[found++] = some[child];
                    }
                }
            }
            cells = Arrays.copyOf(nextCells, 3 * found);
            counts = Arrays.copyOf(nextCounts, found);
        }
        var points = new float[3 * POINTS];
        int done = 0;
        for (int i = 0; i < counts.length; i++) {
            for (int j = 0; j < counts[i]; j++) {
                for (int axis = 0; axis < 3; axis++) {
                    points[done++] = (float) ((cells[3 * i + axis] + random.nextDouble()) / (1 << LEVELS));
                }
            }
        }
        return points;
    }

    /** Shares so many points out among 8 parts, as evenly as whole numbers allow. {@code start}, from 0 to 1, decides who gets the odd ones. */
    static int[] share(float[] logits, int points, double start) {
        float most = Float.NEGATIVE_INFINITY;
        for (float l : logits) {
            most = Math.max(most, l);
        }
        var until = new double[logits.length];
        double all = 0;
        for (int i = 0; i < logits.length; i++) {
            all += Math.exp(logits[i] - most);
            until[i] = all;
        }
        var some = new int[logits.length];
        int part = 0;
        for (int i = 0; i < points; i++) {
            double at = (i + start) / points * all;
            while (part < logits.length - 1 && until[part] < at) {
                part++;
            }
            some[part]++;
        }
        return some;
    }

    /** How much of the thing is in each eighth of the cells with these middles, as logits [POINTS, 8]. */
    float[] cut(float[] middles, int cells, float[] idea) {
        float[] level = weights.row(Painter.silu(weights.row(Sculptor.clock(cells, 1024, 2 * Math.PI), "octree.l_embedder.mlp.0")), "octree.l_embedder.mlp.2");
        float[] moves = weights.row(Painter.silu(level), "octree.adaLN_modulation.1");
        for (int i = 0; i < moves.length; i++) {
            moves[i] += i / WIDTH % 3 == 1 ? 1 : 0;
        }
        return Grad.inference(() -> {
            Tensor x = enter("octree.", middles);
            Tensor latent = Tensor.of(idea, 1, Sculptor.ROWS, Sculptor.CHANNELS);
            Tensor by = Tensor.of(moves, moves.length);
            for (int i = 0; i < CUTS; i++) {
                String at = "octree.blocks." + i + ".";
                x = lookAt(x, by, latent, at, 0);
                x = think(x, by, at, 3 * WIDTH);
            }
            return leave(x, "octree.", 8);
        }).toFloatArray();
    }

    /** The spots around these points, {@link #NUMBERS} for each, as the network says them. */
    float[] around(float[] points, float[] idea) {
        return Grad.inference(() -> {
            Tensor x = enter("gs.", points);
            Tensor latent = Tensor.of(idea, 1, Sculptor.ROWS, Sculptor.CHANNELS);
            for (int i = 0; i < LAYERS; i++) {
                String at = "gs.blocks." + i + ".";
                Tensor by = weights.keep(at + "by", () -> Sculptor.fixed(weights, "none", at + "norm2", "none"));
                Tensor seen = Blocks.look(x, by, weights.weight(at + "self_attn.to_qkv.weight"), weights.full(3 * WIDTH, at + "self_attn.to_qkv.bias"),
                        weights.full(WIDTH, at + "self_attn.q_rms_norm.gamma"), weights.full(WIDTH, at + "self_attn.k_rms_norm.gamma"), LEAST);
                x = Blocks.see(x, by, seen, weights.weight(at + "self_attn.to_out.weight"), weights.full(WIDTH, at + "self_attn.to_out.bias"), 0);
                x = lookAt(x, by, latent, at, 3 * WIDTH);
                x = think(x, by, at, 6 * WIDTH);
            }
            return leave(x, "gs.", NUMBERS);
        }).toFloatArray();
    }

    private Tensor enter(String at, float[] points) {
        Tensor x = dense(Tensor.of(points, 1, POINTS, 3), at + "in_proj").add(Tensor.of(waves(points), 1, POINTS, WIDTH));
        return dense(x, at + "input_layer");
    }

    private Tensor lookAt(Tensor x, Tensor by, Tensor latent, String at, int first) {
        String all = at + "cross_attn.";
        float[] bias = weights.floats(all + "to_kv.bias");
        Tensor q = Blocks.question(x, by, weights.weight(all + "to_q.weight"), weights.full(WIDTH, all + "to_q.bias"), weights.full(WIDTH, all + "q_rms_norm.gamma"), first, LEAST);
        Tensor k = Blocks.key(latent, weights.rows(all + "to_kv.weight", 0, WIDTH), weights.keep(all + "k.bias", () -> Arrays.copyOf(bias, WIDTH)), weights.full(WIDTH, all + "k_rms_norm.gamma"));
        Tensor v = Blocks.value(latent, weights.rows(all + "to_kv.weight", WIDTH, WIDTH), weights.keep(all + "v.bias", () -> Arrays.copyOfRange(bias, WIDTH, 2 * WIDTH)));
        return Blocks.see(x, by, Blocks.lookAt(q, k, v), weights.weight(all + "to_out.weight"), weights.full(WIDTH, all + "to_out.bias"), first);
    }

    private Tensor think(Tensor x, Tensor by, String at, int first) {
        return Blocks.think(x, by, weights.weight(at + "mlp.mlp.0.weight"), weights.full(4 * WIDTH, at + "mlp.mlp.0.bias"), weights.weight(at + "mlp.mlp.2.weight"), weights.full(WIDTH, at + "mlp.mlp.2.bias"), first,
                LEAST);
    }

    private Tensor leave(Tensor x, String at, int numbers) {
        return Blocks.leave(x, weights.keep("plain", () -> Sculptor.fixed(weights, "none")), weights.weight(at + "out_proj.weight"), weights.full(numbers, at + "out_proj.bias"), LEAST_AT_THE_END);
    }

    private Tensor dense(Tensor x, String name) {
        return F.linear(x, weights.weight(name + ".weight").to(DType.F32), weights.full(WIDTH, name + ".bias"));
    }

    /** Where a point is, as waves: for each direction 170 sines and 170 cosines, from half a wave to 512 waves across the cube. */
    private static float[] waves(float[] points) {
        int each = WIDTH / 6;
        var waves = new float[points.length / 3 * WIDTH];
        IntStream.range(0, points.length).parallel().forEach(i -> {
            for (int j = 0; j < each; j++) {
                double angle = Math.PI * points[i] * Math.pow(2, 10.0 * j / (each - 1));
                int at = i / 3 * WIDTH + i % 3 * 2 * each + j;
                waves[at] = (float) Math.sin(angle);
                waves[at + each] = (float) Math.cos(angle);
            }
        });
        return waves;
    }

    /**
     * From what the network says to a file of spots, each 32 bytes, as many viewers read it (".splat"): the middle and the size as 3 floats each, red, green,
     * blue and how solid it is, and a quaternion. Up is -y and the front looks to -z, as usual there. Large and solid spots come first.
     */
    byte[] spots(float[] points, float[] said) {
        float[] apart = weights.floats("gs.points_offset_perturbation");
        float base = weights.floats("gs.base_offset_scale")[0];
        int spots = points.length / 3 * SPOTS;
        var bytes = new byte[spots * BYTES];
        var weight = new double[spots];
        IntStream.range(0, spots).parallel().forEach(i -> {
            int all = i / SPOTS * NUMBERS;
            int spot = i % SPOTS;
            double far = .75 * softplus(said[all + 14 * SPOTS + spot] + base);
            var middle = new double[3];
            var size = new double[3];
            for (int axis = 0; axis < 3; axis++) {
                middle[axis] = points[i / SPOTS * 3 + axis] - .5 + Math.tanh(said[all + 3 * spot + axis] + apart[3 * spot + axis]) * far;
                size[axis] = Math.hypot(softplus(said[all + 6 * SPOTS + 3 * spot + axis] + Math.log(Math.expm1(.004))), .0009);
            }
            double solid = 1 / (1 + Math.exp(-said[all + 13 * SPOTS + spot] - Math.log(.1 / .9)));
            weight[i] = solid * size[0] * size[1] * size[2];
            var turn = new double[4];
            double length = 0;
            for (int j = 0; j < 4; j++) {
                turn[j] = .1 * said[all + 9 * SPOTS + 4 * spot + j] + (j == 0 ? 1 : 0);
                length += turn[j] * turn[j];
            }
            length = Math.sqrt(length);
            var to = ByteBuffer.wrap(bytes, i * BYTES, BYTES).order(ByteOrder.LITTLE_ENDIAN);
            to.putFloat((float) middle[1]).putFloat((float) -middle[2]).putFloat((float) -middle[0]);
            to.putFloat((float) size[1]).putFloat((float) size[2]).putFloat((float) size[0]);
            for (int colour = 0; colour < 3; colour++) {
                to.put(whole((said[all + 3 * SPOTS + 3 * spot + colour] * .28209479177387814 + .5) * 255));
            }
            to.put(whole(solid * 255));
            to.put(whole(turn[0] / length * 128 + 128)).put(whole(turn[2] / length * 128 + 128)).put(whole(-turn[3] / length * 128 + 128)).put(whole(-turn[1] / length * 128 + 128));
        });
        int[] order = IntStream.range(0, spots).boxed().parallel().sorted((a, b) -> Double.compare(weight[b], weight[a])).mapToInt(i -> i).toArray();
        var sorted = new byte[bytes.length];
        for (int i = 0; i < spots; i++) {
            System.arraycopy(bytes, order[i] * BYTES, sorted, i * BYTES, BYTES);
        }
        return sorted;
    }

    private static byte whole(double number) {
        return (byte) Math.clamp((long) number, 0, 255);
    }

    private static double softplus(double x) {
        return x > 30 ? x : Math.log1p(Math.exp(x));
    }

    void release() {
        weights.release();
    }
}

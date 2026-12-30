package darkroom;

import java.util.Arrays;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import ai.beestream.jitnn.CustomOp;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import ai.beestream.jitnn.engine.Node;
import ai.beestream.jitnn.kernels.GemmKernels;
import ai.beestream.jitnn.kernels.GgufKernels;
import ai.beestream.jitnn.kernels.LowPrecision;
import ai.beestream.jitnn.natives.Libs;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.ShortArray;

/** GPU kernels for pictures in 16 bits, [1, channels, rows, cols]. They run inside jitNN's plan, between its convolutions. */
final class Kernels {

    private static final int GROUPS = 32;
    /** Numbers of one attention head. */
    private static final int HEAD = 128;
    /** How many numbers a strip holds, going in and coming out together. */
    private static final int NUMBERS_AT_ONCE = Integer.getInteger("strip.numbers", 1 << 23);

    private Kernels() {
    }

    /** Group norm over the whole picture. Inputs: x, the weight and the bias of the norm. */
    private static final CustomOp NORM = CustomOp.builder("darkroomNorm").inputs(DType.F16, DType.F32, DType.F32).output((in, a) -> in[0].shape(), DType.F16).launch((e, n) -> {
        int channels = n.in(0).dim(1);
        int plane = n.in(0).dim(2) * n.in(0).dim(3);
        int total = channels * plane;
        HalfFloatArray x = e.f16(n.in(0));
        FloatArray weight = e.f32(n.in(1));
        FloatArray bias = e.f32(n.in(2));
        HalfFloatArray y = e.f16(n.out(0));
        FloatArray groups = statistics(e, n.in(0));
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::norm, e.context(), x, groups, weight, bias, y, total, plane, channels / GROUPS));
    }).build();

    /** Mean, and one over the spread, of each group of channels. */
    private static FloatArray statistics(Emitter e, Tensor picture) {
        int cols = picture.dim(3);
        int lines = picture.dim(1) * picture.dim(2);
        HalfFloatArray x = e.f16(picture);
        FloatArray ofLines = e.scratch(2 * lines);
        FloatArray ofGroups = e.scratch(2 * GROUPS);
        e.task(Emitter.blocks1D(lines, 128), (g, id) -> g.task(id, Kernels::lineStatistics, e.context(), x, ofLines, lines, cols));
        e.task(Emitter.grid1D(GROUPS), (g, id) -> g.task(id, Kernels::groupStatistics, e.context(), ofLines, ofGroups, GROUPS, lines / GROUPS));
        return ofGroups;
    }

    /** Inputs: x, the weight and the bias. */
    private static final CustomOp CONVOLUTION = CustomOp.builder("darkroomConvolution").inputs(DType.F16, DType.F16, DType.F32)
            .output((in, a) -> convolved(in), DType.F16).launch((e, n) -> convolve(e, n, false, false)).build();

    /** Group norm and SiLU before the convolution. Inputs: also the weight and the bias of the norm. */
    private static final CustomOp NORM_CONVOLUTION = CustomOp.builder("darkroomNormConvolution").inputs(DType.F16, DType.F16, DType.F32, DType.F32, DType.F32)
            .output((in, a) -> convolved(in), DType.F16).launch((e, n) -> convolve(e, n, true, false)).build();

    /** The same, and what comes out is added to the last input. */
    private static final CustomOp NORM_CONVOLUTION_SUM = CustomOp.builder("darkroomNormConvolutionSum").inputs(DType.F16, DType.F16, DType.F32, DType.F32, DType.F32, DType.F16)
            .output((in, a) -> convolved(in), DType.F16).launch((e, n) -> convolve(e, n, true, true)).build();

    /** Every point becomes 2 x 2 points before the convolution. */
    private static final CustomOp TWICE_CONVOLUTION = CustomOp.builder("darkroomTwiceConvolution").inputs(DType.F16, DType.F16, DType.F32)
            .output((in, a) -> Shape.of(1, in[1].dim(0), 2 * in[0].dim(2), 2 * in[0].dim(3)), DType.F16).launch((e, n) -> convolve(e, n, false, false)).build();

    private static Shape convolved(Tensor[] in) {
        return Shape.of(1, in[1].dim(0), in[0].dim(2), in[0].dim(3));
    }

    /**
     * A convolution over a few rows at a time, so that cuDNN's working memory stays small. Every strip has the same height, and one more row on
     * each side for a 3 x 3 convolution. What comes before and after it is done while a strip is copied, so that it needs no table of its own.
     */
    private static void convolve(Emitter e, Node n, boolean norm, boolean sum) {
        int in = n.in(0).dim(1);
        int out = n.out(0).dim(1);
        int rows = n.out(0).dim(2);
        int cols = n.out(0).dim(3);
        boolean twice = rows > n.in(0).dim(2);
        int size = n.in(1).dim(2);
        int halo = size / 2;
        int window = Math.min(rows, Math.max(8, NUMBERS_AT_ONCE / ((in + out) * cols)));
        HalfFloatArray x = e.f16(n.in(0));
        HalfFloatArray weight = e.f16(n.in(1));
        FloatArray bias = e.f32(n.in(2));
        HalfFloatArray y = e.f16(n.out(0));
        FloatArray groups = norm ? statistics(e, n.in(0)) : null;
        FloatArray normWeight = norm ? e.f32(n.in(3)) : null;
        FloatArray normBias = norm ? e.f32(n.in(4)) : null;
        HalfFloatArray same = sum ? e.f16(n.in(5)) : null;
        int numbersIn = in * window * cols;
        int numbersOut = out * window * cols;
        HalfFloatArray stripIn = e.sharedScratchF16("darkroomStripIn", numbersIn);
        HalfFloatArray stripOut = e.sharedScratchF16("darkroomStripOut", numbersOut);
        for (int done = 0; done < rows;) {
            int top = Math.clamp(done - halo, 0, rows - window);
            int end = top + window == rows ? rows : top + window - halo;
            int from = done;
            if (norm) {
                e.task(Emitter.grid1D(numbersIn),
                        (g, id) -> g.task(id, Kernels::cutNormed, e.context(), x, groups, normWeight, normBias, stripIn, numbersIn, window * cols, rows * cols, top * cols, in / GROUPS));
            } else if (twice) {
                e.task(Emitter.grid1D(numbersIn), (g, id) -> g.task(id, Kernels::cutTwice, e.context(), x, stripIn, numbersIn, window, rows / 2, cols / 2, top));
            } else {
                e.task(Emitter.grid1D(numbersIn), (g, id) -> g.task(id, Kernels::cut, e.context(), x, stripIn, numbersIn, window * cols, rows * cols, top * cols));
            }
            if (!Libs.conv2dHalf(e, stripIn, weight, stripOut, null, 1, in, window, cols, out, window, cols, size, 1, halo, 0)) {
                throw new IllegalStateException("no 16-bit convolution: cuDNN 9 is missing");
            }
            int points = (end - from) * cols;
            int numbers = out * points;
            if (sum) {
                e.task(Emitter.grid1D(numbers),
                        (g, id) -> g.task(id, Kernels::pasteSum, e.context(), stripOut, bias, same, y, numbers, points, window * cols, (from - top) * cols, rows * cols, from * cols));
            } else {
                e.task(Emitter.grid1D(numbers), (g, id) -> g.task(id, Kernels::paste, e.context(), stripOut, bias, y, numbers, points, window * cols, (from - top) * cols, rows * cols, from * cols));
            }
            done = end;
        }
    }

    /** The numbers of a packed weight as BF16, without a table of 32 bits between. There is one operation for each packing. */
    private static final Map<DType, CustomOp> UNPACKED = Map.of(DType.Q4_K, unpacked(DType.Q4_K), DType.Q5_K, unpacked(DType.Q5_K), DType.Q6_K, unpacked(DType.Q6_K), DType.Q8_0, unpacked(DType.Q8_0));

    private static CustomOp unpacked(DType packing) {
        return CustomOp.builder("darkroomUnpacked" + packing).inputs(packing).output((in, a) -> in[0].shape(), DType.BF16).launch((e, n) -> {
            int total = n.out(0).numel();
            ByteArray packed = e.blocks(n.in(0));
            ShortArray y = e.bf16(n.out(0));
            if (packing == DType.Q8_0) {
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::unpackedQ8, e.context(), packed, y, total));
            } else if (packing == DType.Q6_K) {
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::unpackedQ6, e.context(), packed, y, total));
            } else if (packing == DType.Q5_K) {
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::unpackedQ5, e.context(), packed, y, total));
            } else {
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::unpackedQ4, e.context(), packed, y, total));
            }
        }).build();
    }

    /**
     * A 3 x 3 convolution at every second row and column, over a few rows at a time. Beyond the last row and column there are zeros. Inputs: x, the
     * weight and the bias.
     */
    private static final CustomOp HALVED = CustomOp.builder("darkroomHalved").inputs(DType.F16, DType.F16, DType.F32)
            .output((in, a) -> Shape.of(1, in[1].dim(0), in[0].dim(2) / 2, in[0].dim(3) / 2), DType.F16).launch((e, n) -> {
                int in = n.in(0).dim(1);
                int out = n.out(0).dim(1);
                int rows = n.in(0).dim(2);
                int cols = n.in(0).dim(3);
                int rowsOut = n.out(0).dim(2);
                int colsOut = n.out(0).dim(3);
                int window = Math.min(rowsOut, Math.max(8, NUMBERS_AT_ONCE / ((4 * in + out) * colsOut)));
                HalfFloatArray x = e.f16(n.in(0));
                HalfFloatArray weight = e.f16(n.in(1));
                FloatArray bias = e.f32(n.in(2));
                HalfFloatArray y = e.f16(n.out(0));
                int numbersIn = in * (2 * window + 1) * (cols + 1);
                HalfFloatArray stripIn = e.sharedScratchF16("darkroomStripIn", numbersIn);
                HalfFloatArray stripOut = e.sharedScratchF16("darkroomStripOut", out * window * colsOut);
                for (int done = 0; done < rowsOut; done += window) {
                    int top = Math.min(done, rowsOut - window);
                    int from = done;
                    int points = (top + window - from) * colsOut;
                    int numbers = out * points;
                    e.task(Emitter.grid1D(numbersIn), (g, id) -> g.task(id, Kernels::cutWithZeros, e.context(), x, stripIn, numbersIn, 2 * window + 1, rows, cols, 2 * top));
                    if (!Libs.conv2dHalf(e, stripIn, weight, stripOut, null, 1, in, 2 * window + 1, cols + 1, out, window, colsOut, 3, 2, 0, 0)) {
                        throw new IllegalStateException("no 16-bit convolution: cuDNN 9 is missing");
                    }
                    e.task(Emitter.grid1D(numbers), (g, id) -> g.task(id, Kernels::paste, e.context(), stripOut, bias, y, numbers, points, window * colsOut, (from - top) * colsOut, rowsOut * colsOut,
                            from * colsOut));
                }
            }).build();

    /** How many points look at the others at a time: the scores of all would take 700 MB for a picture of 1024 x 1024. */
    private static final int LOOKING = 2048;
    /** Shares of so many points are too small for 16 bits as they are. */
    private static final float SHARES = 1024;

    /** Every point of a picture looks at every other. Inputs: questions, keys and values. */
    private static final CustomOp LOOK = CustomOp.builder("darkroomLook").inputs(DType.F16, DType.F16, DType.F16).output((in, a) -> in[0].shape(), DType.F16).launch((e, n) -> {
        int channels = n.in(0).dim(1);
        int points = n.in(0).dim(2) * n.in(0).dim(3);
        int most = Math.min(LOOKING, points);
        float scale = (float) (1 / Math.sqrt(channels));
        HalfFloatArray q = e.f16(n.in(0));
        HalfFloatArray k = e.f16(n.in(1));
        HalfFloatArray v = e.f16(n.in(2));
        HalfFloatArray y = e.f16(n.out(0));
        HalfFloatArray some = e.scratchF16(channels * most);
        FloatArray scores = e.scratch(most * points); // too large for 16 bits in FLUX.1
        HalfFloatArray shares = e.scratchF16(most * points);
        for (int done = 0; done < points; done += most) {
            int from = done;
            int count = Math.min(most, points - from);
            int numbers = channels * count;
            e.task(Emitter.grid1D(numbers), (g, id) -> g.task(id, Kernels::cut, e.context(), q, some, numbers, count, points, from));
            boolean works = Libs.gemmF16(e, some, k, scores, null, count, points, channels, 1, 0, 0);
            e.task(Emitter.blocks1D(count, 128), (g, id) -> g.task(id, Kernels::shares, e.context(), scores, shares, count, points, scale, SHARES));
            if (!works || !Libs.gemmHalfOut(e, shares, v, some, null, count, channels, points, 0, 1, 0)) {
                throw new IllegalStateException("no 16-bit product: cuBLAS is missing");
            }
            e.task(Emitter.grid1D(numbers), (g, id) -> g.task(id, Kernels::pasteTurned, e.context(), some, y, numbers, channels, points, from, 1 / SHARES));
        }
    }).build();

    /**
     * Questions or keys for attention, straight out of a wide table: normalised, turned by the place of each word, and in 16 bits. One kernel instead
     * of eight, which would each carry the whole table through the memory. Inputs: the table, the scale of the norm, cosine and sine. Attributes: the first
     * column and the heads.
     */
    private static final CustomOp TURNED = CustomOp.builder("darkroomTurned").inputs(DType.F32, DType.F32, DType.F32, DType.F32)
            .output((in, a) -> Shape.of(1, in[0].dim(1), a[1], HEAD), DType.F16).launch((e, n) -> turn(e, n, n.in(0), n.in(1), n.in(2), n.in(3), 0)).build();

    /** The same for two tables with scales of their own, whose rows come one after the other. Inputs: both tables, both scales, cosine and sine. */
    private static final CustomOp TURNED_BOTH = CustomOp.builder("darkroomTurnedBoth").inputs(DType.F32, DType.F32, DType.F32, DType.F32, DType.F32, DType.F32)
            .output((in, a) -> Shape.of(1, in[0].dim(1) + in[1].dim(1), a[1], HEAD), DType.F16).launch((e, n) -> {
                turn(e, n, n.in(0), n.in(2), n.in(4), n.in(5), 0);
                turn(e, n, n.in(1), n.in(3), n.in(4), n.in(5), n.in(0).dim(1));
            }).build();

    private static void turn(Emitter e, Node n, Tensor table, Tensor scales, Tensor cosine, Tensor sine, int first) {
        int column = n.iattr[0];
        int heads = n.iattr[1];
        int cols = table.dim(2);
        int all = table.dim(1) * heads;
        FloatArray wide = e.f32(table);
        FloatArray scale = e.f32(scales);
        FloatArray cos = e.f32(cosine);
        FloatArray sin = e.f32(sine);
        HalfFloatArray y = e.f16(n.out(0));
        e.task(Emitter.blocks1D(all, 64), (g, id) -> g.task(id, Kernels::turned, e.context(), wide, scale, cos, sin, y, all, heads, cols, column, first));
    }

    /** The values for attention: some columns of a wide table, in 16 bits. Attributes: the first column and the heads. */
    private static final CustomOp COLUMNS = CustomOp.builder("darkroomColumns").inputs(DType.F32)
            .output((in, a) -> Shape.of(1, in[0].dim(1), a[1], HEAD), DType.F16).launch((e, n) -> cut(e, n, n.in(0), 0)).build();

    private static final CustomOp COLUMNS_OF_BOTH = CustomOp.builder("darkroomColumnsOfBoth").inputs(DType.F32, DType.F32)
            .output((in, a) -> Shape.of(1, in[0].dim(1) + in[1].dim(1), a[1], HEAD), DType.F16).launch((e, n) -> {
                cut(e, n, n.in(0), 0);
                cut(e, n, n.in(1), n.in(0).dim(1));
            }).build();

    private static void cut(Emitter e, Node n, Tensor table, int first) {
        int column = n.iattr[0];
        int width = n.iattr[1] * HEAD;
        int cols = table.dim(2);
        int total = table.dim(1) * width;
        FloatArray wide = e.f32(table);
        HalfFloatArray y = e.f16(n.out(0));
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::columns, e.context(), wide, y, total, width, cols, column, first * width));
    }

    /** What the heads saw, and beside it the gated numbers from the end of the wide table. */
    private static final CustomOp BESIDE = CustomOp.builder("darkroomBeside").inputs(DType.F16, DType.F32)
            .output((in, a) -> Shape.of(1, in[1].dim(1), in[0].dim(2) * HEAD + (in[1].dim(2) - 3 * in[0].dim(2) * HEAD) / 2), DType.F32).launch((e, n) -> {
                int seenCols = n.in(0).dim(2) * HEAD;
                int cols = n.in(1).dim(2);
                int width = n.out(0).dim(2);
                int total = n.out(0).numel();
                HalfFloatArray seen = e.f16(n.in(0));
                FloatArray wide = e.f32(n.in(1));
                FloatArray y = e.f32(n.out(0));
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::beside, e.context(), seen, wide, y, total, width, seenCols, cols));
            }).build();

    /** Tables of 16 bits, one below the other: jitNN joins only those of 32. There is one operation for each number of tables. */
    private static final Map<Integer, CustomOp> JOINED = new ConcurrentHashMap<>();

    private static CustomOp joined(int tables) {
        var types = new DType[tables];
        Arrays.fill(types, DType.F16);
        return CustomOp.builder("darkroomJoined" + tables).inputs(types).output((in, a) -> Shape.of(1, Arrays.stream(in).mapToInt(t -> t.dim(1)).sum(), in[0].dim(2), in[0].dim(3)), DType.F16).launch((e, n) -> {
            HalfFloatArray y = e.f16(n.out(0));
            int before = 0;
            for (int i = 0; i < tables; i++) {
                HalfFloatArray x = e.f16(n.in(i));
                int total = n.in(i).numel();
                int first = before;
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::joined, e.context(), x, y, total, first));
                before += total;
            }
        }).build();
    }

    /** What the heads saw, for some of the words, and beside it their gated numbers. Attribute: the first of these words. */
    private static final CustomOp BESIDE_PART = CustomOp.builder("darkroomBesidePart").inputs(DType.F16, DType.F16)
            .output((in, a) -> Shape.of(1, in[1].dim(1), in[0].dim(2) * HEAD + in[1].dim(2)), DType.F32).launch((e, n) -> {
                int seenCols = n.in(0).dim(2) * HEAD;
                int width = n.out(0).dim(2);
                int total = n.out(0).numel();
                int first = n.iattr[0];
                HalfFloatArray seen = e.f16(n.in(0));
                HalfFloatArray gated = e.f16(n.in(1));
                FloatArray y = e.f32(n.out(0));
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::besidePart, e.context(), seen, gated, y, total, width, seenCols, first));
            }).build();

    /** Tables [1, words, heads, 128] in 16 bits, one below the other. */
    static Tensor joined(Tensor... tables) {
        return tables.length == 1 ? tables[0] : JOINED.computeIfAbsent(tables.length, Kernels::joined).apply(tables);
    }

    static Tensor beside(Tensor seen, Tensor gated, int first) {
        return BESIDE_PART.apply(new int[] {first}, new float[0], seen, gated);
    }

    static Tensor turned(Tensor wide, int column, Tensor scale, Tensor cos, Tensor sin, int heads) {
        return TURNED.apply(new int[] {column, heads}, new float[0], wide, scale, cos, sin);
    }

    static Tensor turned(Tensor above, Tensor below, int column, Tensor scaleAbove, Tensor scaleBelow, Tensor cos, Tensor sin, int heads) {
        return TURNED_BOTH.apply(new int[] {column, heads}, new float[0], above, below, scaleAbove, scaleBelow, cos, sin);
    }

    static Tensor columns(Tensor wide, int column, int heads) {
        return COLUMNS.apply(new int[] {column, heads}, new float[0], wide);
    }

    static Tensor columns(Tensor above, Tensor below, int column, int heads) {
        return COLUMNS_OF_BOTH.apply(new int[] {column, heads}, new float[0], above, below);
    }

    static Tensor besideGated(Tensor seen, Tensor wide) {
        return BESIDE.apply(seen, wide);
    }

    static Tensor convolution(Tensor x, Tensor weight, Tensor bias) {
        return CONVOLUTION.apply(x, weight, bias);
    }

    static Tensor norm(Tensor x, Tensor weight, Tensor bias) {
        return NORM.apply(x, weight, bias);
    }

    /** Group norm, SiLU, the convolution, and the sum with another picture if there is one. */
    static Tensor normConvolution(Tensor x, Tensor normWeight, Tensor normBias, Tensor weight, Tensor bias, Tensor same) {
        return same == null ? NORM_CONVOLUTION.apply(x, weight, bias, normWeight, normBias) : NORM_CONVOLUTION_SUM.apply(x, weight, bias, normWeight, normBias, same);
    }

    /**
     * Layer norm, then scale and shift, for some rows of x. Three rows of {@code by} are the shift, the scale and the gate for the rows before {@code second},
     * three more those before {@code third}, and three more the rest.
     *
     * @param from  the first row of x
     * @param first where the shift begins in {@code by}
     * @param least is added to the variance
     */
    static void moved(Emitter e, FloatArray x, HalfFloatArray by, HalfFloatArray y, int rows, int width, int from, int first, int second, int third, float least) {
        e.task(Emitter.blocks1D(rows, 128), (g, id) -> g.task(id, Kernels::moved, e.context(), x, by, y, rows, width, from, first, second, third, least));
    }

    /**
     * x [rows, in] times the transpose of the weight [out, in], all in 16 bits, inside another operation: with cuBLAS, or on a Mac with {@link Metal}.
     *
     * @param bias for each column, or null
     * @param gelu whether this follows; cuBLAS only does it if there is a bias
     */
    static void product(Emitter e, HalfFloatArray x, HalfFloatArray weight, HalfFloatArray y, FloatArray bias, int rows, int out, int in, boolean gelu) {
        if (e.isMetal()) {
            Metal.halfProduct(e, x, weight, y, bias, rows, out, in, gelu);
        } else if (!Libs.gemmHalfOut(e, x, weight, y, bias, rows, out, in, 0, 1, (bias == null ? 0 : GemmKernels.BIAS) | (gelu ? GemmKernels.GELU : 0))) {
            throw new IllegalStateException("no 16-bit product: cuBLAS is missing");
        }
    }

    /** Null if this packing has no kernel here. */
    static Tensor unpacked(Tensor weight) {
        CustomOp op = UNPACKED.get(weight.dtype());
        return op == null ? null : op.apply(weight);
    }

    /** Every point looks at every other, with one head. */
    static Tensor look(Tensor q, Tensor k, Tensor v) {
        return LOOK.apply(q, k, v);
    }

    static Tensor halved(Tensor x, Tensor weight, Tensor bias) {
        return HALVED.apply(x, weight, bias);
    }

    /** Every point becomes 2 x 2 points, then the convolution. */
    static Tensor twiceConvolution(Tensor x, Tensor weight, Tensor bias) {
        return TWICE_CONVOLUTION.apply(x, weight, bias);
    }

    /**
     * The number that this thread makes. There are a few threads more than numbers: these make the last one again. An "if" instead would leave
     * TornadoVM in doubt whether the kernel fills its table, and it would copy the empty table to the GPU first.
     */
    static int one(KernelContext kc, int numbers) {
        return TornadoMath.min(kc.globalIdx, numbers - 1);
    }

    /** 64 threads share one head of one word, a pair of neighbours each, so that they read the table side by side. */
    static void turned(KernelContext kc, FloatArray wide, FloatArray scale, FloatArray cos, FloatArray sin, HalfFloatArray y, int all, int heads, int cols, int column, int first) {
        float[] squares = kc.allocateFloatLocalArray(64);
        int head = kc.groupIdx;
        int pair = kc.localIdx;
        if (head < all) {
            int word = head / heads;
            int from = word * cols + column + head % heads * 128 + 2 * pair;
            float a = wide.get(from);
            float b = wide.get(from + 1);
            squares[pair] = a * a + b * b;
            kc.localBarrier();
            float sum = 0;
            for (int i = 0; i < 64; i++) {
                sum += squares[i];
            }
            float by = 1.0f / TornadoMath.sqrt(sum / 128 + 1e-6f);
            a = a * by * scale.get(2 * pair);
            b = b * by * scale.get(2 * pair + 1);
            float c = cos.get((first + word) * 64 + pair);
            float s = sin.get((first + word) * 64 + pair);
            int to = (first * heads + head) * 128 + 2 * pair;
            y.set(to, new HalfFloat(a * c - b * s));
            y.set(to + 1, new HalfFloat(a * s + b * c));
        }
    }

    static void columns(KernelContext kc, FloatArray wide, HalfFloatArray y, int total, int width, int cols, int column, int to) {
        int i = one(kc, total);
        y.set(to + i, new HalfFloat(wide.get(i / width * cols + column + i % width)));
    }

    static void joined(KernelContext kc, HalfFloatArray x, HalfFloatArray y, int total, int first) {
        int i = one(kc, total);
        y.set(first + i, x.get(i));
    }

    static void besidePart(KernelContext kc, HalfFloatArray seen, HalfFloatArray gated, FloatArray y, int total, int width, int seenCols, int first) {
        int i = one(kc, total);
        int row = i / width;
        int col = i % width;
        if (col < seenCols) {
            y.set(i, seen.get((first + row) * seenCols + col).getFloat32());
        } else {
            y.set(i, gated.get(row * (width - seenCols) + col - seenCols).getFloat32());
        }
    }

    /** A row of the wide table has questions, keys and values, then the numbers that are gated and those that gate them. */
    static void beside(KernelContext kc, HalfFloatArray seen, FloatArray wide, FloatArray y, int total, int width, int seenCols, int cols) {
        int i = one(kc, total);
        int word = i / width;
        int col = i % width;
        if (col < seenCols) {
            y.set(i, seen.get(word * seenCols + col).getFloat32());
        } else {
            int at = word * cols + 3 * seenCols + col - seenCols;
            float v = wide.get(at);
            y.set(i, v / (1.0f + TornadoMath.exp(-v)) * wide.get(at + width - seenCols));
        }
    }

    /**
     * Mean and variance of each line of each channel. 128 threads read neighbouring numbers of one line. They add up how far each is from the first, which
     * stays exact in 32 bits.
     */
    static void lineStatistics(KernelContext kc, HalfFloatArray x, FloatArray out, int lines, int cols) {
        float[] sums = kc.allocateFloatLocalArray(256);
        int line = kc.groupIdx;
        int thread = kc.localIdx;
        if (line < lines) {
            float first = x.get(line * cols).getFloat32();
            float sum = 0;
            float squares = 0;
            for (int i = thread; i < cols; i += 128) {
                float d = x.get(line * cols + i).getFloat32() - first;
                sum += d;
                squares += d * d;
            }
            sums[thread] = sum;
            sums[128 + thread] = squares;
            kc.localBarrier();
            if (thread == 0) {
                sum = 0;
                squares = 0;
                for (int i = 0; i < 128; i++) {
                    sum += sums[i];
                    squares += sums[128 + i];
                }
                float mean = sum / cols;
                out.set(2 * line, first + mean);
                out.set(2 * line + 1, squares / cols - mean * mean);
            }
        }
    }

    /** Mean, and one over the spread, of each group. Uses the distance of each line from the mean, which stays exact in 32 bits. */
    static void groupStatistics(KernelContext kc, FloatArray lines, FloatArray out, int groups, int each) {
        int group = kc.globalIdx;
        if (group < groups) {
            float sum = 0;
            for (int i = 0; i < each; i++) {
                sum += lines.get(2 * (group * each + i));
            }
            float mean = sum / each;
            float squares = 0;
            for (int i = 0; i < each; i++) {
                float d = lines.get(2 * (group * each + i)) - mean;
                squares += lines.get(2 * (group * each + i) + 1) + d * d;
            }
            out.set(2 * group, mean);
            out.set(2 * group + 1, 1.0f / TornadoMath.sqrt(squares / each + 1e-6f));
        }
    }

    static void norm(KernelContext kc, HalfFloatArray x, FloatArray groups, FloatArray weight, FloatArray bias, HalfFloatArray y, int total, int plane, int channelsInGroup) {
        int i = one(kc, total);
        y.set(i, new HalfFloat(normed(x.get(i).getFloat32(), groups, weight, bias, i / plane, channelsInGroup)));
    }

    private static float normed(float v, FloatArray groups, FloatArray weight, FloatArray bias, int channel, int channelsInGroup) {
        int group = channel / channelsInGroup;
        return (v - groups.get(2 * group)) * groups.get(2 * group + 1) * weight.get(channel) + bias.get(channel);
    }

    /** Copies some rows of every channel, after group norm and SiLU. */
    static void cutNormed(KernelContext kc, HalfFloatArray x, FloatArray groups, FloatArray weight, FloatArray bias, HalfFloatArray strip, int numbers, int stripPlane, int plane, int offset,
            int channelsInGroup) {
        int i = one(kc, numbers);
        int channel = i / stripPlane;
        float v = normed(x.get(channel * plane + offset + i % stripPlane).getFloat32(), groups, weight, bias, channel, channelsInGroup);
        strip.set(i, new HalfFloat(v / (1.0f + TornadoMath.exp(-v))));
    }

    /** Copies some rows of a picture that is twice as large: each point is there 2 x 2 times. */
    static void cutTwice(KernelContext kc, HalfFloatArray x, HalfFloatArray strip, int numbers, int stripRows, int rows, int cols, int top) {
        int i = one(kc, numbers);
        int col = i % (2 * cols);
        int row = top + i / (2 * cols) % stripRows;
        int channel = i / (2 * cols * stripRows);
        strip.set(i, x.get((channel * rows + row / 2) * cols + col / 2));
    }

    /** Softmax of each row, times a number. 128 threads share one row. */
    static void shares(KernelContext kc, FloatArray scores, HalfFloatArray shares, int rows, int cols, float scale, float by) {
        float[] shared = kc.allocateFloatLocalArray(128);
        int row = kc.groupIdx;
        int thread = kc.localIdx;
        if (row < rows) {
            float most = -3.0e38f;
            for (int i = thread; i < cols; i += 128) {
                most = TornadoMath.max(most, scores.get(row * cols + i));
            }
            shared[thread] = most;
            kc.localBarrier();
            for (int i = 0; i < 128; i++) {
                most = TornadoMath.max(most, shared[i]);
            }
            kc.localBarrier();
            float sum = 0;
            for (int i = thread; i < cols; i += 128) {
                sum += TornadoMath.exp((scores.get(row * cols + i) - most) * scale);
            }
            shared[thread] = sum;
            kc.localBarrier();
            sum = 0;
            for (int i = 0; i < 128; i++) {
                sum += shared[i];
            }
            for (int i = thread; i < cols; i += 128) {
                shares.set(row * cols + i, new HalfFloat(TornadoMath.exp((scores.get(row * cols + i) - most) * scale) / sum * by));
            }
        }
    }

    /** From one row for each point to one for each channel. */
    static void pasteTurned(KernelContext kc, HalfFloatArray x, HalfFloatArray y, int numbers, int channels, int points, int from, float by) {
        int i = one(kc, numbers);
        y.set(i % channels * points + from + i / channels, new HalfFloat(x.get(i).getFloat32() * by));
    }

    /** Copies some rows of every channel. */
    static void cut(KernelContext kc, HalfFloatArray x, HalfFloatArray strip, int numbers, int stripPlane, int plane, int offset) {
        int i = one(kc, numbers);
        strip.set(i, x.get(i / stripPlane * plane + offset + i % stripPlane));
    }

    /** Puts the finished rows of every channel in their place, and adds the bias and what is there in another picture. */
    static void pasteSum(KernelContext kc, HalfFloatArray strip, FloatArray bias, HalfFloatArray same, HalfFloatArray y, int numbers, int points, int stripPlane, int stripOffset, int plane, int offset) {
        int i = one(kc, numbers);
        int channel = i / points;
        int point = i % points;
        int to = channel * plane + offset + point;
        y.set(to, new HalfFloat(strip.get(channel * stripPlane + stripOffset + point).getFloat32() + bias.get(channel) + same.get(to).getFloat32()));
    }

    /** Puts the finished rows of every channel in their place, and adds the bias. */
    static void paste(KernelContext kc, HalfFloatArray strip, FloatArray bias, HalfFloatArray y, int numbers, int points, int stripPlane, int stripOffset, int plane, int offset) {
        int i = one(kc, numbers);
        int channel = i / points;
        int point = i % points;
        y.set(channel * plane + offset + point, new HalfFloat(strip.get(channel * stripPlane + stripOffset + point).getFloat32() + bias.get(channel)));
    }

    /** 32 numbers of 8 bits after the scale that they share. */
    /** 128 threads share one place. */
    static void moved(KernelContext kc, FloatArray x, HalfFloatArray by, HalfFloatArray y, int places, int width, int from, int first, int second, int third, float least) {
        float[] sums = kc.allocateFloatLocalArray(128);
        int place = kc.groupIdx;
        int thread = kc.localIdx;
        if (place < places) {
            int at = (from + place) * width;
            int kind = place < second ? 0 : place < third ? 1 : 2;
            int by0 = first + kind * 3 * width;
            float sum = 0;
            for (int i = thread; i < width; i += 128) {
                sum += x.get(at + i);
            }
            sums[thread] = sum;
            kc.localBarrier();
            float mean = 0;
            for (int i = 0; i < 128; i++) {
                mean += sums[i];
            }
            mean = mean / width;
            kc.localBarrier();
            float squares = 0;
            for (int i = thread; i < width; i += 128) {
                float d = x.get(at + i) - mean;
                squares += d * d;
            }
            sums[thread] = squares;
            kc.localBarrier();
            float all = 0;
            for (int i = 0; i < 128; i++) {
                all += sums[i];
            }
            float spread = 1.0f / TornadoMath.sqrt(all / width + least);
            for (int i = thread; i < width; i += 128) {
                y.set(place * width + i, new HalfFloat((x.get(at + i) - mean) * spread * (1 + by.get(by0 + width + i).getFloat32()) + by.get(by0 + i).getFloat32()));
            }
        }
    }

    static void unpackedQ8(KernelContext kc, ByteArray packed, ShortArray y, int total) {
        int i = one(kc, total);
        int block = i / 32 * 34;
        y.set(i, LowPrecision.toBF16(packed.getHalfFloat(block).getFloat32() * packed.get(block + 2 + i % 32)));
    }

    static void unpackedQ6(KernelContext kc, ByteArray packed, ShortArray y, int total) {
        int i = one(kc, total);
        y.set(i, LowPrecision.toBF16(GgufKernels.q6_k(packed, i)));
    }

    static void unpackedQ5(KernelContext kc, ByteArray packed, ShortArray y, int total) {
        int i = one(kc, total);
        y.set(i, LowPrecision.toBF16(GgufKernels.q5_k(packed, i)));
    }

    static void unpackedQ4(KernelContext kc, ByteArray packed, ShortArray y, int total) {
        int i = one(kc, total);
        y.set(i, LowPrecision.toBF16(GgufKernels.q4_k(packed, i)));
    }

    /** Copies some rows of every channel, and one more column. What lies outside of the picture is zero. */
    static void cutWithZeros(KernelContext kc, HalfFloatArray x, HalfFloatArray strip, int numbers, int stripRows, int rows, int cols, int top) {
        int i = one(kc, numbers);
        int col = i % (cols + 1);
        int row = top + i / (cols + 1) % stripRows;
        int channel = i / ((cols + 1) * stripRows);
        float v = 0;
        if (col < cols && row < rows) {
            v = x.get((channel * rows + row) * cols + col).getFloat32();
        }
        strip.set(i, new HalfFloat(v));
    }
}

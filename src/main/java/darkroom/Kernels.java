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

    /** Group norm over the whole picture, then SiLU. Inputs: x, the weight and the bias of the norm. */
    private static final CustomOp NORM_SILU = CustomOp.builder("darkroomNormSilu").inputs(DType.F16, DType.F32, DType.F32).output((in, a) -> in[0].shape(), DType.F16).launch((e, n) -> {
        int channels = n.in(0).dim(1);
        int plane = n.in(0).dim(2) * n.in(0).dim(3);
        int cols = n.in(0).dim(3);
        int lines = channels * n.in(0).dim(2);
        int total = channels * plane;
        HalfFloatArray x = e.f16(n.in(0));
        FloatArray weight = e.f32(n.in(1));
        FloatArray bias = e.f32(n.in(2));
        HalfFloatArray y = e.f16(n.out(0));
        FloatArray ofLines = e.scratch(2 * lines);
        FloatArray ofGroups = e.scratch(2 * GROUPS);
        e.task(Emitter.grid1D(lines), (g, id) -> g.task(id, Kernels::lineStatistics, e.context(), x, ofLines, lines, cols));
        e.task(Emitter.grid1D(GROUPS), (g, id) -> g.task(id, Kernels::groupStatistics, e.context(), ofLines, ofGroups, GROUPS, lines / GROUPS));
        e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::normSilu, e.context(), x, ofGroups, weight, bias, y, total, plane, channels / GROUPS));
    }).build();

    private static final CustomOp TWICE = CustomOp.builder("darkroomTwice").inputs(DType.F16)
            .output((in, a) -> Shape.of(1, in[0].dim(1), 2 * in[0].dim(2), 2 * in[0].dim(3)), DType.F16).launch((e, n) -> {
                int rows = n.in(0).dim(2);
                int cols = n.in(0).dim(3);
                int total = n.out(0).numel();
                HalfFloatArray x = e.f16(n.in(0));
                HalfFloatArray y = e.f16(n.out(0));
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::twice, e.context(), x, y, total, rows, cols));
            }).build();

    /**
     * A convolution over a few rows at a time, so that cuDNN's working memory stays small. Every strip has the same height, and one more row on
     * each side for a 3 x 3 convolution. Inputs: x, the weight and the bias.
     */
    private static final CustomOp CONVOLUTION = CustomOp.builder("darkroomConvolution").inputs(DType.F16, DType.F16, DType.F32)
            .output((in, a) -> Shape.of(1, in[1].dim(0), in[0].dim(2), in[0].dim(3)), DType.F16).launch((e, n) -> {
                int in = n.in(0).dim(1);
                int out = n.out(0).dim(1);
                int rows = n.in(0).dim(2);
                int cols = n.in(0).dim(3);
                int size = n.in(1).dim(2);
                int halo = size / 2;
                int window = Math.min(rows, Math.max(8, NUMBERS_AT_ONCE / ((in + out) * cols)));
                HalfFloatArray x = e.f16(n.in(0));
                HalfFloatArray weight = e.f16(n.in(1));
                FloatArray bias = e.f32(n.in(2));
                HalfFloatArray y = e.f16(n.out(0));
                int numbersIn = in * window * cols;
                int numbersOut = out * window * cols;
                HalfFloatArray stripIn = e.sharedScratchF16("darkroomStripIn", numbersIn);
                HalfFloatArray stripOut = e.sharedScratchF16("darkroomStripOut", numbersOut);
                for (int done = 0; done < rows;) {
                    int top = Math.clamp(done - halo, 0, rows - window);
                    int end = top + window == rows ? rows : top + window - halo;
                    int from = done;
                    e.task(Emitter.grid1D(numbersIn), (g, id) -> g.task(id, Kernels::cut, e.context(), x, stripIn, numbersIn, window * cols, rows * cols, top * cols));
                    if (!Libs.conv2dHalf(e, stripIn, weight, stripOut, null, 1, in, window, cols, out, window, cols, size, 1, halo, 0)) {
                        throw new IllegalStateException("no 16-bit convolution: cuDNN 9 is missing");
                    }
                    int points = (end - from) * cols;
                    int numbers = out * points;
                    e.task(Emitter.grid1D(numbers), (g, id) -> g.task(id, Kernels::paste, e.context(), stripOut, bias, y, numbers, points, window * cols, (from - top) * cols, rows * cols, from * cols));
                    done = end;
                }
            }).build();

    /** The numbers of a packed weight as BF16, without a table of 32 bits between. There is one operation for each packing. */
    private static final Map<DType, CustomOp> UNPACKED = Map.of(DType.Q4_K, unpacked(DType.Q4_K), DType.Q8_0, unpacked(DType.Q8_0));

    private static CustomOp unpacked(DType packing) {
        return CustomOp.builder("darkroomUnpacked" + packing).inputs(packing).output((in, a) -> in[0].shape(), DType.BF16).launch((e, n) -> {
            int total = n.out(0).numel();
            ByteArray packed = e.blocks(n.in(0));
            ShortArray y = e.bf16(n.out(0));
            if (packing == DType.Q8_0) {
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::unpackedQ8, e.context(), packed, y, total));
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

    /** Rows of a table [1, places, heads, 128] for some blocks: their own, or what they look at. Attributes: rows, columns, first block, blocks, side of a block and of what it takes. */
    private static final CustomOp BLOCKS = CustomOp.builder("darkroomBlocks").inputs(DType.F16)
            .output((in, a) -> Shape.of(a[3], a[4] * a[5], in[0].dim(2), HEAD), DType.F16).launch((e, n) -> {
                int rows = n.iattr[0];
                int cols = n.iattr[1];
                int first = n.iattr[2];
                int high = n.iattr[4];
                int wide = n.iattr[5];
                int back = n.iattr[6];
                int width = n.in(0).dim(2) * HEAD;
                int total = n.out(0).numel();
                HalfFloatArray x = e.f16(n.in(0));
                HalfFloatArray y = e.f16(n.out(0));
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::blocks, e.context(), x, y, total, width, rows, cols, first, high, wide, back));
            }).build();

    /** Minus infinity for each place of a block and each that the block looks at but this place does not see, else 0. The input only says that there is a GPU. */
    private static final CustomOp UNSEEN = CustomOp.builder("darkroomUnseen").inputs(DType.F16)
            .output((in, a) -> Shape.of(a[3], 1, Places.BLOCK * Places.BLOCK, Places.around(a[0]) * Places.around(a[1])), DType.F32).launch((e, n) -> {
                int rows = n.iattr[0];
                int cols = n.iattr[1];
                int first = n.iattr[2];
                int total = n.out(0).numel();
                FloatArray y = e.f32(n.out(0));
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::unseen, e.context(), y, total, rows, cols, first));
            }).build();

    /** What the places of all blocks saw, back in the order of the places, in 32 bits. There is one operation for each number of tables. */
    private static final Map<Integer, CustomOp> PLACED = new ConcurrentHashMap<>();

    private static CustomOp placed(int tables) {
        var types = new DType[tables];
        Arrays.fill(types, DType.F16);
        return CustomOp.builder("darkroomPlaced" + tables).inputs(types).output((in, a) -> Shape.of(1, a[0] * a[1], in[0].dim(2) * HEAD), DType.F32).launch((e, n) -> {
            int rows = n.iattr[0];
            int cols = n.iattr[1];
            FloatArray y = e.f32(n.out(0));
            int before = 0;
            for (int i = 0; i < tables; i++) {
                HalfFloatArray x = e.f16(n.in(i));
                int width = n.in(i).dim(2) * HEAD;
                int total = n.in(i).numel();
                int first = before;
                e.task(Emitter.grid1D(total), (g, id) -> g.task(id, Kernels::placed, e.context(), x, y, total, width, rows, cols, first));
                before += n.in(i).dim(0);
            }
        }).build();
    }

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

    static Tensor normSilu(Tensor x, Tensor weight, Tensor bias) {
        return NORM_SILU.apply(x, weight, bias);
    }

    /** Null if this packing has no kernel here. */
    static Tensor unpacked(Tensor weight) {
        CustomOp op = UNPACKED.get(weight.dtype());
        return op == null ? null : op.apply(weight);
    }

    static Tensor halved(Tensor x, Tensor weight, Tensor bias) {
        return HALVED.apply(x, weight, bias);
    }

    /** The places of some blocks. */
    static Tensor block(Tensor x, Places places, int first, int count) {
        return BLOCKS.apply(new int[] {places.rows(), places.cols(), first, count, Places.BLOCK, Places.BLOCK, 0}, new float[0], x);
    }

    /** All that these blocks look at. */
    static Tensor around(Tensor x, Places places, int first, int count) {
        return BLOCKS.apply(new int[] {places.rows(), places.cols(), first, count, Places.around(places.rows()), Places.around(places.cols()), 1}, new float[0], x);
    }

    static Tensor unseen(Tensor x, Places places, int first, int count) {
        return UNSEEN.apply(new int[] {places.rows(), places.cols(), first, count}, new float[0], x);
    }

    static Tensor placed(Places places, Tensor... blocks) {
        return PLACED.computeIfAbsent(blocks.length, Kernels::placed).apply(new int[] {places.rows(), places.cols()}, new float[0], blocks);
    }

    /** Every point becomes 2 x 2 points. */
    static Tensor twice(Tensor x) {
        return TWICE.apply(x);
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
        int i = kc.globalIdx;
        if (i < total) {
            y.set(to + i, new HalfFloat(wide.get(i / width * cols + column + i % width)));
        }
    }

    static void joined(KernelContext kc, HalfFloatArray x, HalfFloatArray y, int total, int first) {
        int i = kc.globalIdx;
        if (i < total) {
            y.set(first + i, x.get(i));
        }
    }

    static void besidePart(KernelContext kc, HalfFloatArray seen, HalfFloatArray gated, FloatArray y, int total, int width, int seenCols, int first) {
        int i = kc.globalIdx;
        if (i < total) {
            int row = i / width;
            int col = i % width;
            if (col < seenCols) {
                y.set(i, seen.get((first + row) * seenCols + col).getFloat32());
            } else {
                y.set(i, gated.get(row * (width - seenCols) + col - seenCols).getFloat32());
            }
        }
    }

    /** A row of the wide table has questions, keys and values, then the numbers that are gated and those that gate them. */
    static void beside(KernelContext kc, HalfFloatArray seen, FloatArray wide, FloatArray y, int total, int width, int seenCols, int cols) {
        int i = kc.globalIdx;
        if (i < total) {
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
    }

    /** Mean and variance of each line of each channel. */
    static void lineStatistics(KernelContext kc, HalfFloatArray x, FloatArray out, int lines, int cols) {
        int line = kc.globalIdx;
        if (line < lines) {
            float sum = 0;
            for (int i = 0; i < cols; i++) {
                sum += x.get(line * cols + i).getFloat32();
            }
            float mean = sum / cols;
            float squares = 0;
            for (int i = 0; i < cols; i++) {
                float d = x.get(line * cols + i).getFloat32() - mean;
                squares += d * d;
            }
            out.set(2 * line, mean);
            out.set(2 * line + 1, squares / cols);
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

    static void normSilu(KernelContext kc, HalfFloatArray x, FloatArray groups, FloatArray weight, FloatArray bias, HalfFloatArray y, int total, int plane, int channelsInGroup) {
        int i = kc.globalIdx;
        if (i < total) {
            int channel = i / plane;
            int group = channel / channelsInGroup;
            float v = (x.get(i).getFloat32() - groups.get(2 * group)) * groups.get(2 * group + 1) * weight.get(channel) + bias.get(channel);
            y.set(i, new HalfFloat(v / (1.0f + TornadoMath.exp(-v))));
        }
    }

    static void twice(KernelContext kc, HalfFloatArray x, HalfFloatArray y, int total, int rows, int cols) {
        int i = kc.globalIdx;
        if (i < total) {
            int col = i % (2 * cols);
            int row = i / (2 * cols) % (2 * rows);
            int channel = i / (4 * rows * cols);
            y.set(i, x.get((channel * rows + row / 2) * cols + col / 2));
        }
    }

    /** Copies some rows of every channel. */
    static void cut(KernelContext kc, HalfFloatArray x, HalfFloatArray strip, int numbers, int stripPlane, int plane, int offset) {
        int i = kc.globalIdx;
        if (i < numbers) {
            strip.set(i, x.get(i / stripPlane * plane + offset + i % stripPlane));
        }
    }

    /** Puts the finished rows of every channel in their place, and adds the bias. */
    static void paste(KernelContext kc, HalfFloatArray strip, FloatArray bias, HalfFloatArray y, int numbers, int points, int stripPlane, int stripOffset, int plane, int offset) {
        int i = kc.globalIdx;
        if (i < numbers) {
            int channel = i / points;
            int point = i % points;
            y.set(channel * plane + offset + point, new HalfFloat(strip.get(channel * stripPlane + stripOffset + point).getFloat32() + bias.get(channel)));
        }
    }

    /** 32 numbers of 8 bits after the scale that they share. */
    static void unpackedQ8(KernelContext kc, ByteArray packed, ShortArray y, int total) {
        int i = kc.globalIdx;
        if (i < total) {
            int block = i / 32 * 34;
            y.set(i, LowPrecision.toBF16(packed.getHalfFloat(block).getFloat32() * packed.get(block + 2 + i % 32)));
        }
    }

    static void unpackedQ4(KernelContext kc, ByteArray packed, ShortArray y, int total) {
        int i = kc.globalIdx;
        if (i < total) {
            y.set(i, LowPrecision.toBF16(GgufKernels.q4_k(packed, i)));
        }
    }

    /** Copies some rows of every channel, and one more column. What lies outside of the picture is zero. */
    static void cutWithZeros(KernelContext kc, HalfFloatArray x, HalfFloatArray strip, int numbers, int stripRows, int rows, int cols, int top) {
        int i = kc.globalIdx;
        if (i < numbers) {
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

    static void blocks(KernelContext kc, HalfFloatArray x, HalfFloatArray y, int total, int width, int rows, int cols, int first, int high, int wide, int back) {
        int i = kc.globalIdx;
        if (i < total) {
            int place = i / width % (high * wide);
            int block = first + i / width / (high * wide);
            int across = (cols + Places.BLOCK - 1) / Places.BLOCK;
            int top = Places.start(block / across, rows);
            int left = Places.start(block % across, cols);
            if (back == 1) {
                top = Places.from(top, high, rows);
                left = Places.from(left, wide, cols);
            }
            y.set(i, x.get(((top + place / wide) * cols + left + place % wide) * width + i % width));
        }
    }

    static void unseen(KernelContext kc, FloatArray y, int total, int rows, int cols, int first) {
        int i = kc.globalIdx;
        if (i < total) {
            int high = Places.around(rows);
            int wide = Places.around(cols);
            int seen = i % (high * wide);
            int place = i / (high * wide) % (Places.BLOCK * Places.BLOCK);
            int block = first + i / (high * wide) / (Places.BLOCK * Places.BLOCK);
            int across = (cols + Places.BLOCK - 1) / Places.BLOCK;
            int top = Places.start(block / across, rows);
            int left = Places.start(block % across, cols);
            int down = Places.from(top, high, rows) + seen / wide - Places.from(top + place / Places.BLOCK, Places.SEEN, rows);
            int right = Places.from(left, wide, cols) + seen % wide - Places.from(left + place % Places.BLOCK, Places.SEEN, cols);
            float v = -3.0e38f;
            if (down >= 0 && down < Places.SEEN && right >= 0 && right < Places.SEEN) {
                v = 0;
            }
            y.set(i, v);
        }
    }

    /** A place that is in two blocks is taken from the first. */
    static void placed(KernelContext kc, HalfFloatArray x, FloatArray y, int total, int width, int rows, int cols, int first) {
        int i = kc.globalIdx;
        if (i < total) {
            int place = i / width % (Places.BLOCK * Places.BLOCK);
            int block = first + i / width / (Places.BLOCK * Places.BLOCK);
            int across = (cols + Places.BLOCK - 1) / Places.BLOCK;
            int row = Places.start(block / across, rows) + place / Places.BLOCK;
            int col = Places.start(block % across, cols) + place % Places.BLOCK;
            if (row / Places.BLOCK == block / across && col / Places.BLOCK == block % across) {
                y.set((row * cols + col) * width + i % width, x.get(i).getFloat32());
            }
        }
    }
}

package darkroom;

import java.io.EOFException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.F;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.gguf.GgufFile;
import ai.beestream.jitnn.ops.Gguf;

/** The weights of one GGUF file, read when first needed. */
final class Weights {

    /** Without a GPU, unpacking takes longer than the product, so the unpacked weights stay in memory. */
    private static final boolean UNPACKED = "cpu".equals(System.getProperty("jitnn.backend"));

    private final GgufFile file;
    private final DType products;
    private Thread ahead;
    private volatile boolean released;
    private final Map<String, Tensor> read = new ConcurrentHashMap<>();

    /**
     * @param products the type of the numbers in {@link #linear}: BF16 runs on the tensor cores and adds up in FP32, FP32 is exact but takes three times longer
     */
    Weights(Path path, DType products) throws IOException {
        this.products = products;
        this.file = GgufFile.open(path);
    }

    /** Unpacks what {@link #linear} will need. Not while a pass is being recorded: this one ends it. */
    void prepare(Iterable<String> names) throws IOException {
        for (String name : UNPACKED ? names : java.util.List.<String>of()) {
            read.put(name, Tensor.persistent(Tensor.wrap(Gguf.dequantize(file.tensor(name, true)).toFloatArray(), dims(name))));
        }
    }

    /** Reads the whole file, on another thread: there is time for that while the GPU works on something else. */
    void readAhead() {
        ahead = Thread.ofPlatform().daemon().name("weights").start(() -> file.tensorInfos().keySet().stream().takeWhile(_ -> !released).forEach(this::get));
    }

    Tensor get(String name) {
        return read.computeIfAbsent(name, n -> {
            try {
                return file.tensor(n, true); // mapping needs a field that TornadoVM 8.3.1 no longer has
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
    }

    private static final int BLOCK = 256; // numbers that are packed together, into so many bytes:
    private static final int PACKED = 210;

    /**
     * Some rows of a table, unpacked, from the file: the table of all words would take 1.6 GB of the GPU for the few in a prompt. Null if it is not packed as
     * Q6_K, like the one that Darkroom downloads.
     */
    float[] rows(String name, int[] rows) {
        var info = file.info(name);
        int width = dims(name)[1];
        if (!info.type().name().equals("Q6_K") || width % BLOCK != 0) {
            return null;
        }
        int bytes = width / BLOCK * PACKED;
        var numbers = new float[rows.length * width];
        var before = new HashMap<Integer, Integer>();
        try (var channel = FileChannel.open(file.path())) {
            var packed = ByteBuffer.allocate(bytes).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < rows.length; i++) {
                Integer same = before.putIfAbsent(rows[i], i);
                if (same != null) {
                    System.arraycopy(numbers, same * width, numbers, i * width, width);
                    continue;
                }
                packed.clear();
                long from = info.offset() + (long) rows[i] * bytes;
                while (packed.hasRemaining()) {
                    if (channel.read(packed, from + packed.position()) < 0) {
                        throw new EOFException(file.path() + " ends too early");
                    }
                }
                for (int block = 0; block < width / BLOCK; block++) {
                    unpack(packed, block * PACKED, numbers, i * width + block * BLOCK);
                }
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return numbers;
    }

    /** One block of Q6_K: the low 4 bits of 256 numbers, their high 2 bits, a scale for each 16 of them, and one for all. */
    static void unpack(ByteBuffer packed, int at, float[] numbers, int to) {
        float all = Float.float16ToFloat(packed.getShort(at + 208));
        for (int i = 0; i < BLOCK; i++) {
            int part = i / 128;
            int quarter = i % 128 / 32;
            int place = i % 32;
            int low = packed.get(at + part * 64 + quarter % 2 * 32 + place) >> quarter / 2 * 4 & 15;
            int high = packed.get(at + 128 + part * 32 + place) >> quarter * 2 & 3;
            numbers[to + i] = all * packed.get(at + 192 + i / 16) * ((high << 4 | low) - 32);
        }
    }

    /** The product with a packed weight. */
    Tensor linear(Tensor x, String name) {
        if (JitnnRuntime.onMetal() && x.numel() / x.dim(-1) < Metal.FEWEST) {
            return Gguf.linear(x, get(name), null);
        }
        if (JitnnRuntime.onMetal()) {
            Tensor weight = Metal.unpacked(get(name));
            int[] shape = x.shape().dims();
            int last = shape.length - 1;
            Tensor y = Metal.product(x.reshape(x.numel() / shape[last], shape[last]).half(), weight);
            shape[last] = weight.dim(0);
            return y.reshape(shape);
        }
        if (!UNPACKED) {
            if (products == DType.F32) {
                return Gguf.linear(x, get(name), null);
            }
            Tensor packed = get(name);
            Tensor unpacked = products == DType.BF16 && JitnnRuntime.onCuda() ? Kernels.unpacked(packed) : null;
            Tensor weight = unpacked == null ? Gguf.dequantize(packed).to(products) : unpacked;
            int[] shape = x.shape().dims();
            int last = shape.length - 1;
            // as a plain table: with a batch in front, even of one, jitNN does not take cuBLAS for these types
            Tensor y = x.reshape(x.numel() / shape[last], shape[last]).to(products).matmul(weight, false, true);
            shape[last] = weight.dim(0);
            return y.reshape(shape);
        }
        return F.linear(x, get(name), null);
    }

    /** Gives the memory back, here and on the GPU. */
    void release() {
        released = true;
        if (ahead != null) {
            try {
                ahead.join();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        read.values().forEach(Tensor::release);
        read.clear();
    }

    private int[] dims(String name) {
        return java.util.Arrays.stream(file.info(name).shape()).mapToInt(Math::toIntExact).toArray();
    }
}

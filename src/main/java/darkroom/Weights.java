package darkroom;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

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
    private final Map<String, Tensor> read = new HashMap<>();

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

    Tensor get(String name) {
        return read.computeIfAbsent(name, n -> {
            try {
                return file.tensor(n, true); // mapping needs a field that TornadoVM 8.3.1 no longer has
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
    }

    /** The product with a packed weight. */
    Tensor linear(Tensor x, String name) {
        if (JitnnRuntime.onMetal() && x.numel() / x.dim(-1) < Metal.FEWEST) {
            return Gguf.linear(x, get(name), null);
        }
        if (JitnnRuntime.onMetal()) {
            Tensor weight = Gguf.dequantize(get(name)).half();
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
            Tensor weight = Gguf.dequantize(get(name)).to(products);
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
        read.values().forEach(Tensor::release);
        read.clear();
    }

    private int[] dims(String name) {
        return java.util.Arrays.stream(file.info(name).shape()).mapToInt(Math::toIntExact).toArray();
    }
}

package darkroom;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.gguf.GgufFile;
import ai.beestream.jitnn.ops.Gguf;

/** The weights of one GGUF file, read when first needed. */
final class Weights {

    /** Without a GPU, unpacking takes longer than the product, so the unpacked weights stay in memory. */
    private static final boolean UNPACKED = "cpu".equals(System.getProperty("jitnn.backend"));

    /** The products run in BF16 on the tensor cores, and add up in FP32. The model was published in BF16. */
    private static final ai.beestream.jitnn.DType FORMAT = System.getProperty("format") == null ? null : ai.beestream.jitnn.DType.valueOf(System.getProperty("format"));

    private final GgufFile file;
    private final Map<String, Tensor> read = new HashMap<>();

    Weights(Path path) throws IOException {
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
        if (!UNPACKED) {
            return FORMAT != null ? x.to(FORMAT).matmul(Gguf.dequantize(get(name)).to(FORMAT), false, true) : Gguf.linear(x, get(name), null);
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

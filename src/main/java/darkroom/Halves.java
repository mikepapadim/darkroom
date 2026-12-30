package darkroom;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.IntStream;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.io.SafeTensors;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;

/** The weights of one safetensors file that has them in 16 bits, read when first needed. They lie outside the heap. */
final class Halves {

    private final Path file;
    private final Map<String, SafeTensors.Entry> entries;
    private final Map<List<Object>, Tensor> kept = new HashMap<>();
    private final Map<String, float[]> onHeap = new HashMap<>();

    Halves(Path file) throws IOException {
        this.file = file;
        this.entries = SafeTensors.readHeader(file).entries();
    }

    boolean has(String name) {
        return entries.containsKey(name);
    }

    /** One matrix, or several of the same width, one below the other. In 16 bits. */
    Tensor weight(String... names) {
        return kept.computeIfAbsent(List.of((Object[]) names), _ -> {
            int cols = cols(names[0]);
            int numbers = Arrays.stream(names).mapToInt(this::numbers).sum();
            var all = new HalfFloatArray(numbers);
            int done = 0;
            for (String name : names) {
                read(name, all.getSegment().asSlice(2L * done, 2L * numbers(name)));
                done += numbers(name);
            }
            return Tensor.persistent(all, DType.F16, numbers / cols, cols);
        });
    }

    /** Some rows of a matrix, in 16 bits. */
    Tensor rows(String name, int first, int rows) {
        return kept.computeIfAbsent(List.of(name, first, rows), _ -> {
            int cols = cols(name);
            var some = new HalfFloatArray(rows * cols);
            try (Arena arena = Arena.ofConfined()) {
                var all = arena.allocate(2L * numbers(name), 8);
                read(name, all);
                MemorySegment.copy(all, 2L * first * cols, some.getSegment(), 0, 2L * rows * cols);
            }
            return Tensor.persistent(some, DType.F16, rows, cols);
        });
    }

    /** Numbers that stay on the GPU, in 32 bits, such as a bias. What the file does not have is zero. */
    Tensor full(int size, String... names) {
        return kept.computeIfAbsent(List.of("full", List.of(names)), _ -> {
            var all = new float[size * names.length];
            for (int i = 0; i < names.length; i++) {
                if (has(names[i])) {
                    System.arraycopy(floats(names[i]), 0, all, i * size, size);
                }
            }
            return Tensor.persistent(Tensor.of(all, all.length));
        });
    }

    /** Keeps numbers that are worked out once. */
    Tensor keep(String name, Supplier<float[]> worker) {
        var known = kept.get(List.of(name));
        if (known == null) {
            float[] numbers = worker.get();
            known = Tensor.persistent(Tensor.of(numbers, numbers.length));
            kept.put(List.of(name), known);
        }
        return known;
    }

    /** Numbers for the CPU. Nobody may change them, since they are kept for the next time. */
    float[] floats(String name) {
        return onHeap.computeIfAbsent(name, this::read);
    }

    private float[] read(String name) {
        try (Arena arena = Arena.ofConfined()) {
            int numbers = numbers(name);
            var halves = arena.allocate(2L * numbers, 8);
            read(name, halves);
            short[] shorts = halves.toArray(ValueLayout.JAVA_SHORT);
            var floats = new float[numbers];
            for (int i = 0; i < numbers; i++) {
                floats[i] = Float.float16ToFloat(shorts[i]);
            }
            return floats;
        }
    }

    /** A matrix times one row, on the CPU, and its bias. */
    float[] row(float[] x, String name) {
        float[] weight = floats(name + ".weight");
        float[] y = floats(name + ".bias").clone();
        IntStream.range(0, y.length).parallel().forEach(i -> {
            float sum = 0;
            for (int j = 0; j < x.length; j++) {
                sum += weight[i * x.length + j] * x[j];
            }
            y[i] += sum;
        });
        return y;
    }

    private int numbers(String name) {
        return Math.toIntExact(entry(name).numel());
    }

    private int cols(String name) {
        return (int) (entry(name).numel() / entry(name).shape()[0]);
    }

    private SafeTensors.Entry entry(String name) {
        var entry = entries.get(name);
        if (entry == null) {
            throw new IllegalStateException(file.getFileName() + " has no " + name);
        }
        return entry;
    }

    private void read(String name, MemorySegment to) {
        var entry = entry(name);
        try {
            SafeTensors.read(file, entry, to);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        if (entry.dtype() == DType.BF16) {
            IntStream.range(0, Math.ceilDiv((int) entry.numel(), 1 << 16)).parallel().forEach(part -> {
                // through an array: a native image is slow with single numbers of a segment
                var some = new short[(int) Math.min(1 << 16, entry.numel() - ((long) part << 16))];
                MemorySegment.copy(to, ValueLayout.JAVA_SHORT, (long) part << 17, some, 0, some.length);
                for (int i = 0; i < some.length; i++) {
                    some[i] = Float.floatToFloat16(Float.intBitsToFloat(some[i] << 16));
                }
                MemorySegment.copy(some, 0, to, ValueLayout.JAVA_SHORT, (long) part << 17, some.length);
            });
        } else if (entry.dtype() != DType.F16) {
            throw new IllegalStateException(name + " is not in 16 bits");
        }
    }

    void release() {
        kept.values().forEach(Tensor::release);
        kept.clear();
        onHeap.clear();
    }
}

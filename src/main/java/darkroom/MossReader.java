package darkroom;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.models.qwen35.Qwen35;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Specials;

/** Reads a prompt with Qwen3.5 9B in jinfer, on the CPU. MOSS-Image wants what the network has in mind after its last layer, for every word. */
final class MossReader {

    static final int WIDTH = 4096;
    static final int LONGEST = 1024;

    private final Qwen35 network;
    private final float[] norm;

    MossReader(Path file) throws IOException {
        // the collector frees it when nobody holds the network: a native image cannot close a shared arena
        network = Qwen35.loadModel(file, Arena.ofAuto());
        norm = floats(network.weights().outputNorm(), WIDTH);
        // While Java compiles jinfer's loops, sums round in another order, and the first picture would differ from the next ones with the same seed.
        read("A warm lamp");
    }

    /** The prompt as a chat message, up to where the network would start to think. */
    int[] numbers(String prompt) {
        var tokenizer = network.tokenizer();
        int[] ids = Specials.of(tokenizer).encode(tokenizer, "<|im_start|>user\n" + prompt.strip() + "<|im_end|>\n<|im_start|>assistant\n<think>\n").toArray();
        return ids.length > LONGEST ? java.util.Arrays.copyOf(ids, LONGEST) : ids;
    }

    /** One row of {@link #WIDTH} numbers for each word. */
    float[] read(String prompt) {
        return read(numbers(prompt));
    }

    float[] read(int[] ids) {
        var state = network.newState(ids.length, ids.length);
        network.ingest(state, Batch.prefill(ids));
        float[] rows = floats(last(state), ids.length * WIDTH);
        for (int row = 0; row < ids.length; row++) {
            double squares = 0;
            for (int i = 0; i < WIDTH; i++) {
                squares += (double) rows[row * WIDTH + i] * rows[row * WIDTH + i];
            }
            float scale = (float) (1 / Math.sqrt(squares / WIDTH + network.configuration().rmsNormEps()));
            for (int i = 0; i < WIDTH; i++) {
                rows[row * WIDTH + i] *= scale * norm[i];
            }
        }
        return rows;
    }

    /** jinfer 0.4.1 has no public way to the numbers before the final norm, only to the logits made from them. */
    @SuppressWarnings("unchecked")
    private static MemoryView<MemorySegment> last(Qwen35.State state) {
        try {
            var field = Qwen35.State.class.getDeclaredField("residual");
            field.setAccessible(true);
            return (MemoryView<MemorySegment>) field.get(state);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("another version of jinfer?", e);
        }
    }

    private static float[] floats(MemoryView<MemorySegment> view, int count) {
        float[] values = new float[count];
        MemorySegment.copy(view.memory().base(), ValueLayout.JAVA_FLOAT_UNALIGNED, view.byteOffset(), values, 0, count);
        return values;
    }
}

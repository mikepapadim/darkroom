package darkroom;

import com.oracle.svm.core.annotate.Substitute;
import com.oracle.svm.core.annotate.TargetClass;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.gguf.GgufFile;
import ai.beestream.jitnn.gguf.GgufTensorInfo;
import uk.ac.manchester.tornado.api.types.arrays.TornadoNativeArray;

/**
 * Only for the build of the native image, which compiles all that could run. Mapping a weight from its file needs a field that TornadoVM 8.3.1
 * no longer has. Darkroom never maps, and without a mapping jitNN copies.
 */
@TargetClass(GgufFile.class)
final class NativeImage {

    private NativeImage() {
    }

    @Substitute
    private TornadoNativeArray mapped(GgufTensorInfo info, DType type) {
        return null;
    }
}

package darkroom;

import java.io.IOException;
import java.nio.file.Path;
import java.util.HashMap;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;

/** The way back from {@link Developer}: scans a picture into points, with the encoder of FLUX.1. Needs an NVIDIA GPU. */
final class Scanner extends Layers {

    Scanner(Path file) throws IOException {
        super(file, "encoder.");
    }

    /** Pictures of one shape, [3, rows, cols] from -1 to 1, to points [16, rows / 8, cols / 8]. */
    float[][] scan(float[][] pictures, int rows, int cols) {
        var points = new float[pictures.length][];
        var kept = new HashMap<String, Tensor>();
        try {
            for (int i = 0; i < pictures.length; i++) {
                float[] picture = pictures[i];
                points[i] = Grad.inference(() -> {
                    Tensor x = halfConv(Tensor.of(picture, 1, 3, rows, cols).half(), "encoder.conv_in", kept);
                    for (int block = 0; block < 4; block++) {
                        String at = "encoder.down_blocks." + block + ".";
                        for (int j = 0; j < 2; j++) {
                            x = halfResidual(x, at + "resnets." + j + ".", kept);
                        }
                        if (block < 3) {
                            String half = at + "downsamplers.0.conv";
                            x = Kernels.halved(x, keep(half + ".weight", kept), keep(half + ".bias", kept));
                        }
                    }
                    x = halfNormConv(halfMiddle(x, "encoder.", kept), "encoder.conv_norm_out", "encoder.conv_out", null, kept);
                    // 16 likeliest values, then 16 for how sure they are, which nobody needs here
                    return x.to(DType.F32).narrow(1, 0, 16);
                }).toFloatArray();
            }
        } finally {
            clear(kept);
        }
        return points;
    }
}

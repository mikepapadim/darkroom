package darkroom;

import java.io.IOException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/** The way back from {@link Developer}: scans a picture into points, with the encoder of FLUX.1 or FLUX.2. */
final class Scanner extends Layers {

    Scanner(Path file) throws IOException {
        super(file, "encoder.", "quant_conv.", "bn.running");
    }

    /** One picture, [3, rows, cols] from -1 to 1, to patches as {@link Painter} sees them, [rows / 16 * cols / 16, 128]. Only with FLUX.2. */
    float[] patches(float[] picture, int rows, int cols) {
        float[] points = scan(new float[][] {picture}, rows, cols)[0];
        float[] mean = weights.get("bn.running_mean").values();
        float[] spread = weights.get("bn.running_var").values();
        int across = cols / 16;
        var patches = new float[points.length];
        for (int i = 0; i < patches.length; i++) {
            int number = i % Painter.CHANNELS;
            int patch = i / Painter.CHANNELS;
            int row = patch / across * 2 + number / 2 % 2;
            int col = patch % across * 2 + number % 2;
            patches[i] = (points[(number / 4 * (rows / 8) + row) * (cols / 8) + col] - mean[number]) / (float) Math.sqrt(spread[number] + 1e-5);
        }
        return patches;
    }

    /** Pictures of one shape, [3, rows, cols] from -1 to 1, to points [16, rows / 8, cols / 8], or 32 with FLUX.2. */
    float[][] scan(float[][] pictures, int rows, int cols) {
        var points = new float[pictures.length][];
        var kept = new HashMap<String, Tensor>();
        try {
            for (int i = 0; i < pictures.length; i++) {
                float[] picture = pictures[i];
                points[i] = Grad.inference(() -> {
                    if (JitnnRuntime.onMetal()) {
                        return onMetal(picture, rows, cols, kept);
                    }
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
                    if (weights.containsKey("quant_conv.weight")) {
                        x = halfConv(x, "quant_conv", kept);
                    }
                    // the likeliest values, then as many for how sure they are, which nobody needs here
                    return x.to(DType.F32).narrow(1, 0, x.dim(1) / 2);
                }).toFloatArray();
            }
        } finally {
            clear(kept);
        }
        return points;
    }

    /** The channels of a point lie beside each other here, and there are 16 at least. */
    private Tensor onMetal(float[] picture, int rows, int cols, Map<String, Tensor> kept) {
        var padded = new float[rows * cols * 16];
        for (int i = 0; i < picture.length; i++) {
            padded[i % (rows * cols) * 16 + i / (rows * cols)] = picture[i];
        }
        Tensor x = metalConv(Metal.enlarge(Tensor.of(padded, 1, rows, cols, 16).half(), 1), "encoder.conv_in", kept);
        for (int block = 0; block < 4; block++) {
            String at = "encoder.down_blocks." + block + ".";
            for (int j = 0; j < 2; j++) {
                x = metalResidual(x, at + "resnets." + j + ".", kept);
            }
            if (block < 3) {
                x = metalConv(Metal.edged(x), at + "downsamplers.0.conv", 2, kept);
            }
        }
        x = metalConv(metalNorm(metalMiddle(x, "encoder.", kept), "encoder.conv_norm_out", true, 1, kept), "encoder.conv_out", kept);
        return x.to(DType.F32).narrow(3, 0, 16).permute(0, 3, 1, 2);
    }
}

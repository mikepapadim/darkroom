package darkroom;

import java.awt.image.BufferedImage;
import java.io.IOException;

/** A rough look at a picture that is not finished: 2 x 2 colours for each patch, by one matrix. */
final class Preview {

    private final float[][] matrix;

    Preview() throws IOException {
        try (var in = Preview.class.getResourceAsStream("/preview.txt")) {
            this.matrix = new String(in.readAllBytes()).lines().map(line -> {
                String[] numbers = line.split(" ");
                float[] row = new float[numbers.length];
                for (int i = 0; i < row.length; i++) {
                    row[i] = Float.parseFloat(numbers[i]);
                }
                return row;
            }).toArray(float[][]::new);
        }
    }

    BufferedImage of(float[] patches, int rows, int cols) {
        var image = new BufferedImage(cols * 2, rows * 2, BufferedImage.TYPE_INT_RGB);
        for (int p = 0; p < rows * cols; p++) {
            float[] colours = matrix[128].clone();
            for (int c = 0; c < 128; c++) {
                for (int i = 0; i < 12; i++) {
                    colours[i] += patches[p * 128 + c] * matrix[c][i];
                }
            }
            for (int i = 0; i < 4; i++) {
                image.setRGB(p % cols * 2 + i % 2, p / cols * 2 + i / 2, Print.colour(colours[i * 3], colours[i * 3 + 1], colours[i * 3 + 2]));
            }
        }
        return image;
    }
}

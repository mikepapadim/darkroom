package darkroom;

/** The shape of a picture, in patches of 16 x 16 pixels: square, or 7 to 4, lying or standing. All shapes of one size have about as many patches. */
record Frame(int rows, int cols) {

    static final int PATCH = 16;

    /**
     * @param size  256, 512, 768 or 1024, the side of the square one
     * @param shape wide, tall or anything else for square
     */
    static Frame of(int size, String shape) {
        int n = size / 256;
        return switch (shape == null ? "" : shape) {
            case "wide" -> new Frame(12 * n, 21 * n);
            case "tall" -> new Frame(21 * n, 12 * n);
            default -> new Frame(16 * n, 16 * n);
        };
    }

    /** Whether this is one of the shapes above. A panorama is not. */
    boolean usual() {
        for (int size = 256; size <= 1024; size += 256) {
            if (equals(of(size, "square")) || equals(of(size, "wide")) || equals(of(size, "tall"))) {
                return true;
            }
        }
        return false;
    }

    /** The same shape at size 1024. */
    Frame large() {
        return of(1024, cols > rows ? "wide" : cols < rows ? "tall" : "square");
    }

    int patches() {
        return rows * cols;
    }

    int width() {
        return cols * PATCH;
    }

    int height() {
        return rows * PATCH;
    }
}

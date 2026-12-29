package darkroom;

/**
 * The places of a picture, for a network in which each sees only the 31 x 31 around it. At the edge these are the nearest 31. Blocks of 16 x 16 places
 * look together, at all that any of them sees: 46 x 46. If a side cannot be divided by 16, its last block reaches back into the one before.
 */
record Places(int rows, int cols) {

    static final int SEEN = 31;
    static final int BLOCK = 16;
    private static final int AROUND = BLOCK + SEEN - 1;

    Places {
        if (rows < SEEN || cols < SEEN) {
            throw new IllegalArgumentException("too small: " + rows + " x " + cols);
        }
    }

    int count() {
        return rows * cols;
    }

    int blocks() {
        return Math.ceilDiv(rows, BLOCK) * Math.ceilDiv(cols, BLOCK);
    }

    /** How many places a block looks at. */
    int around() {
        return around(rows) * around(cols);
    }

    // the kernels use these too, so there are only plain numbers

    static int around(int side) {
        return Math.min(AROUND, side);
    }

    /** The first row or column of a block. */
    static int start(int block, int side) {
        return Math.min(block * BLOCK, side - BLOCK);
    }

    /** The first row or column that a place, or the first place of a block, sees, if so many are seen in all. */
    static int from(int place, int seen, int side) {
        return Math.min(Math.max(place - SEEN / 2, 0), side - seen);
    }
}

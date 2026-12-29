package darkroom;

import ai.beestream.jitnn.JitnnRuntime;

/**
 * What is on the GPU. Reader, painter and developer take turns there, since they do not fit together with a large picture. With a small one they do, and then
 * they stay for the next picture: copying them there again takes longer than painting. Only the thread of the GPU uses this.
 */
final class Gpu {

    /** So many GB must be free for all three with a picture of 512 x 512, and so many may Java use. */
    private static final double FREE = 6.3;
    private static final double ALLOWED = 6;

    private static Frame staying;

    private Gpu() {
    }

    /** Whether the networks are there for a picture of this shape. For another shape they would need as much memory again. */
    static boolean has(Frame shape) {
        return staying != null && staying.equals(shape);
    }

    /**
     * Whether there is room for all of them.
     *
     * @param free    the bytes that are free on the GPU
     * @param allowed what Java may use, as in "6GB"
     */
    static boolean fits(double free, String allowed) {
        return free > FREE * (1 << 30) && allowed != null && allowed.matches("[0-9]+GB") && Integer.parseInt(allowed.replace("GB", "")) >= ALLOWED;
    }

    /** From now on they stay, for pictures of this shape. Null if they must take turns. */
    static void keep(Frame shape) {
        staying = shape;
    }

    static boolean stays() {
        return staying != null;
    }

    /** One network has done its part of a picture, and makes room for the next unless all of them stay. */
    static void next() {
        if (staying == null) {
            JitnnRuntime.reset();
        }
    }

    static void clear() {
        staying = null;
        JitnnRuntime.reset();
    }
}

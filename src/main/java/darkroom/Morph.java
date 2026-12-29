package darkroom;

/**
 * The pictures between two pictures. Each is a blend of both under noise, which the painter clears up with a blend of both descriptions, so it
 * finds something that could be a picture of its own, where a cross-fade would show two at once.
 */
final class Morph {

    static final int BETWEEN = 7;

    /** The noise level at which the pictures are blended, as a step of the painter. At the first one, nothing would be left of the two pictures. */
    static final int FIRST = 1;

    private Morph() {
    }

    /** How far each picture is on the way, from 0 to 1. Most happens around the middle, so more of them are there. */
    static double part(int picture) {
        double side = 2.0 * (picture + 1) / (BETWEEN + 1) - 1;
        return 0.5 + 0.5 * Math.signum(side) * Math.pow(Math.abs(side), 1.5);
    }

    /** Between two tables, in a straight line. */
    static float[] line(float[] a, float[] b, double part) {
        var mixed = new float[a.length];
        for (int i = 0; i < mixed.length; i++) {
            mixed[i] = (float) (a[i] * (1 - part) + b[i] * part);
        }
        return mixed;
    }

    /** Between two tables of noise, along the sphere: the straight line would lead through noise that is too quiet. */
    static float[] arc(float[] a, float[] b, double part) {
        double both = 0;
        double first = 0;
        double second = 0;
        for (int i = 0; i < a.length; i++) {
            both += a[i] * b[i];
            first += a[i] * a[i];
            second += b[i] * b[i];
        }
        double angle = Math.acos(Math.clamp(both / Math.sqrt(first * second), -1, 1));
        if (angle < 1e-3) {
            return line(a, b, part);
        }
        double left = Math.sin((1 - part) * angle) / Math.sin(angle);
        double right = Math.sin(part * angle) / Math.sin(angle);
        var mixed = new float[a.length];
        for (int i = 0; i < mixed.length; i++) {
            mixed[i] = (float) (a[i] * left + b[i] * right);
        }
        return mixed;
    }
}

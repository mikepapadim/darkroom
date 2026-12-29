package darkroom;

/**
 * The pictures between two pictures. Each is a blend of both under noise, which the painter clears up with a blend of both descriptions, so it
 * finds something that could be a picture of its own, where a cross-fade would show two at once.
 */
final class Morph {

    private Morph() {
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

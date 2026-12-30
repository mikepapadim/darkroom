package darkroom;

import java.io.IOException;
import java.util.Random;
import java.util.function.BiConsumer;

import ai.beestream.jitnn.JitnnRuntime;

/** Makes a thing in space from a picture of it: looks at it, thinks of a shape step by step, and casts it in small spots of colour. The networks take turns. */
final class Statue {

    /** How far it is. */
    enum Stage {
        LOOKING, SCULPTING, CASTING
    }

    private Statue() {
    }

    /**
     * @param colours the thing on black, [3, side, side] between 0 and 1, as {@link Cutout} makes it
     * @param tell    hears of each stage, and in {@link Stage#SCULPTING} of each step that is done
     * @return a file of spots, see {@link Caster#spots}
     */
    static byte[] make(float[] colours, int side, int steps, long seed, BiConsumer<Stage, Integer> tell) throws IOException {
        tell.accept(Stage.LOOKING, 0);
        var sight = new Sight(Files.SIGHT.path());
        float[] seen = sight.look(colours, side);
        sight.release();
        JitnnRuntime.reset();
        var bright = new float[colours.length];
        for (int i = 0; i < bright.length; i++) {
            bright[i] = 2 * colours[i] - 1;
        }
        float[] patches = new Scanner(Files.DEVELOPER.path()).patches(bright, side, side);
        var sculptor = new Sculptor(Files.SCULPTOR.path());
        float[] idea;
        try {
            sculptor.show(seen, patches);
            var random = new Random(seed);
            idea = new float[Sculptor.NUMBERS];
            for (int i = 0; i < idea.length; i++) {
                idea[i] = (float) random.nextGaussian();
            }
            float[] levels = Sculptor.levels(steps);
            for (int step = 0; step < steps; step++) {
                tell.accept(Stage.SCULPTING, step);
                float[] way = sculptor.look(idea, levels[step]);
                for (int i = 0; i < idea.length; i++) {
                    idea[i] += (levels[step + 1] - levels[step]) * way[i];
                }
            }
        } finally {
            sculptor.release();
            JitnnRuntime.reset();
        }
        tell.accept(Stage.CASTING, 0);
        var caster = new Caster(Files.CASTER.path());
        try {
            return caster.cast(java.util.Arrays.copyOf(idea, Sculptor.ROWS * Sculptor.CHANNELS), seed);
        } finally {
            caster.release();
            JitnnRuntime.reset();
        }
    }
}

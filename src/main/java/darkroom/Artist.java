package darkroom;

import java.io.IOException;
import java.util.List;
import java.util.function.Supplier;

import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

/** Who paints. All of them think in the same patches, so one can go on where another stopped, and one {@link Developer} is enough. */
enum Artist {

    FLUX_2("flux", "FLUX.2 klein 4B", List.of(), "", true, true, Flux2::new),
    MOSS("moss", "MOSS-Image", Files.TO_PAINT_WITH_MOSS, "", false, false, Moss::new),
    FLUX_3("flux3", "FLUX.3 Image klein", Files.TO_PAINT_WITH_FLUX_3, "FLUX Kommunity License", true, true, Flux3::new);

    /** What the page calls it. */
    final String key;
    /** The name of the network, as it stands in every picture. */
    final String network;
    /** What must be downloaded when it is first chosen. */
    final List<Files> files;
    /** What must be agreed to before that, or nothing for the Apache License. */
    final String licence;
    /** Whether it can change a picture as a whole. Everything else that begins with a picture is done by {@link #FLUX_2}. */
    final boolean changes;
    /** Whether jitNN reads the words on the GPU, or jinfer on the CPU. */
    final boolean readsOnGpu;
    private final Supplier<Networks> networks;

    Artist(String key, String network, List<Files> files, String licence, boolean changes, boolean readsOnGpu, Supplier<Networks> networks) {
        this.key = key;
        this.network = network;
        this.files = files;
        this.licence = licence;
        this.changes = changes;
        this.readsOnGpu = readsOnGpu;
        this.networks = networks;
    }

    /** The one that the page asks for; {@link #FLUX_2} if it does not say. */
    static Artist of(String key) {
        for (Artist artist : values()) {
            if (artist.key.equals(key)) {
                return artist;
            }
        }
        return FLUX_2;
    }

    /** The one that made a picture with this text in it. */
    static Artist in(String source) {
        for (Artist artist : values()) {
            if (source.contains(artist.network)) {
                return artist;
            }
        }
        return FLUX_2;
    }

    Networks networks() {
        return networks.get();
    }

    /** What a reader has in mind after reading a prompt: a row of numbers for each word. */
    record Thoughts(int words, float[] numbers) {

        Tensor onGpu() {
            return Tensor.persistent(Tensor.of(numbers, 1, words, numbers.length / words));
        }
    }

    /**
     * A reader and a painter, each opened when it is first needed. They stay in the memory of the host between pictures, so that they are read from the disk
     * once. On the GPU they take turns. Only the thread of the GPU uses them.
     */
    interface Networks {

        Thoughts read(String prompt) throws IOException;

        /** The noise from 1 to 0 on the way to a clean picture, one more than there are steps. */
        float[] levels(int patches);

        /**
         * One look at a noisy picture.
         *
         * @param earlier the patches of a picture to change, or null
         * @param next    the level after this look
         * @return the way to the clean picture
         */
        float[] look(Tensor noisy, Frame frame, Tensor earlier, Frame before, Tensor thoughts, float level, float next) throws IOException;

        void release();
    }

    private static final int STEPS = 4;

    private static final class Flux2 implements Networks {

        private PromptReader reader;
        private Painter painter;

        @Override
        public Thoughts read(String prompt) throws IOException {
            if (reader == null) {
                reader = new PromptReader(PromptReader.Kind.QWEN3, Files.READER.path(), Files.TOKENIZER.path());
            }
            float[] numbers = reader.read(prompt).toFloatArray();
            JitnnRuntime.reset();
            return new Thoughts(PromptReader.LENGTH, numbers);
        }

        @Override
        public float[] levels(int patches) {
            return Painter.levels(STEPS, patches);
        }

        @Override
        public float[] look(Tensor noisy, Frame frame, Tensor earlier, Frame before, Tensor thoughts, float level, float next) throws IOException {
            if (painter == null) {
                painter = new Painter(Files.PAINTER.path());
            }
            return painter.look(noisy, frame, earlier, before, thoughts, level).toFloatArray();
        }

        @Override
        public void release() {
            if (reader != null) {
                reader.release();
            }
            if (painter != null) {
                painter.release();
            }
        }
    }

    private static final class Moss implements Networks {

        private MossReader reader;
        private MossPainter painter;

        @Override
        public Thoughts read(String prompt) throws IOException {
            if (reader == null) {
                reader = new MossReader(Files.MOSS_READER.path());
            }
            float[] numbers = reader.read(prompt);
            return new Thoughts(numbers.length / MossReader.WIDTH, numbers);
        }

        @Override
        public float[] levels(int patches) {
            return MossPainter.levels(STEPS);
        }

        @Override
        public float[] look(Tensor noisy, Frame frame, Tensor earlier, Frame before, Tensor thoughts, float level, float next) throws IOException {
            if (painter == null) {
                painter = new MossPainter(Files.MOSS.path(), Files.MOSS_STEPS.path());
            }
            return painter.look(noisy, frame, thoughts, level).toFloatArray();
        }

        @Override
        public void release() {
            if (painter != null) {
                painter.release();
            }
        }
    }

    private static final class Flux3 implements Networks {

        private PromptReader reader;
        private Flux3Painter painter;

        @Override
        public Thoughts read(String prompt) throws IOException {
            if (reader == null) {
                reader = new PromptReader(PromptReader.Kind.QWEN3_VL, Files.FLUX_3_READER.path(), Files.TOKENIZER.path());
            }
            Tensor thoughts = reader.read(prompt);
            int words = thoughts.dim(1);
            float[] numbers = thoughts.toFloatArray();
            JitnnRuntime.reset();
            return new Thoughts(words, numbers);
        }

        @Override
        public float[] levels(int patches) {
            return Flux3Painter.levels(Flux3Painter.STEPS);
        }

        @Override
        public float[] look(Tensor noisy, Frame frame, Tensor earlier, Frame before, Tensor thoughts, float level, float next) throws IOException {
            if (painter == null) {
                painter = new Flux3Painter(Files.FLUX_3.path());
            }
            return painter.look(noisy, frame, earlier, before, thoughts, level, next).toFloatArray();
        }

        @Override
        public void release() {
            if (reader != null) {
                reader.release();
            }
            if (painter != null) {
                painter.release();
            }
        }
    }
}

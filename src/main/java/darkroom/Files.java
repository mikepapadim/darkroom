package darkroom;

import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.function.DoubleConsumer;

/** What is downloaded once: 5.3 GB of networks, 2.7 GB for the writer when it is first asked, 10.1 GB for MOSS-Image and 6.2 GB for FLUX.3 when they are first chosen, and 2.4 GB for the enlarger. Every file is pinned by its SHA-256. */
enum Files {

    PAINTER("flux-2-klein-4b-Q4_K_M.gguf", "https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF/resolve/a09d5bb51ac4000ccd9643d10e9db3ed14200508/flux-2-klein-4b-Q4_K_M.gguf", 2_604_311_104L,
            "0b25d143c8469b342bc5af3bce92b783bf6b0636d285f7b2f75e38af63af9a15"),
    DEVELOPER("flux-2-vae.safetensors", "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/e7b7dc27f91deacad38e78976d1f2b499d76a294/vae/diffusion_pytorch_model.safetensors", 168_120_878,
            "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04"),
    TOKENIZER("qwen3-tokenizer.json", "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/e7b7dc27f91deacad38e78976d1f2b499d76a294/tokenizer/tokenizer.json", 11_422_654,
            "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    READER("Qwen3-4B-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q4_K_M.gguf", 2_497_281_312L,
            "f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a"),
    WRITER("Qwen3.5-4B-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf", 2_740_937_888L,
            "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"),
    MOSS("MOSS-Image-SFT-Q4_K_M.gguf", "https://huggingface.co/unsloth/MOSS-Image-SFT-GGUF/resolve/40d3b35cea314e6069cd09bd5ac9a4005760b3b1/MOSS-Image-SFT-Q4_K_M.gguf", 3_199_422_624L,
            "8ea25e701e8fd1bcede9117288f4d63702b7f8433d200d50cd6b327e4ee2b7b9"),
    MOSS_STEPS("moss_image_sft_4step_v2.0.safetensors", "https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps/resolve/2ded95c37a029360245926fe72e475e30039bbfb/moss_image_sft_4step_v2.0.safetensors", 1_189_176_752,
            "154c7f1455c3bf9925945c2f1ea2e4f09d0d0c67256081384a094b2b585f913f"),
    MOSS_READER("Qwen3.5-9B-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf", 5_680_522_464L,
            "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"),
    FLUX_3("flux-3-image-klein-Q4_K_M.gguf", "https://huggingface.co/unsloth/flux-3-image-klein-GGUF/resolve/12ef13ce920d53f45fe805093910c899668b9e76/flux-3-image-klein-Q4_K_M.gguf", 3_666_908_064L,
            "a0fe17e27da7660832a3ae3fe35b9c5cd0d81566a4ea5ec7bb4a26421d4f8542"),
    FLUX_3_READER("Qwen3-VL-4B-Instruct-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF/resolve/00c00da0690c4b14b5539b02c4ea5d7c9102b35e/Qwen3-VL-4B-Instruct-Q4_K_M.gguf", 2_497_282_336L,
            "d4dcd426bfba75752a312b266b80fec8136fbaca13c62d93b7ac41fa67f0492b"),
    ENLARGER("Kandinsky-ImageSR-2.0-Flash-Q8_0.gguf", "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-GGUF/resolve/4c1adf1eac12d9a48734c28583c834aa9fb77a6d/Kandinsky-ImageSR-2.0-Flash-Q8_0.gguf", 2_198_999_776L,
            "44cc74a132d8f06a570b2ec6954d8542772bf0b54e9314bf576a871991af80b9"),
    SCANNER("flux-1-vae.safetensors", "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/resolve/18fa6a871d88c80bc02c92cfe36e8d8eaf98bff6/vae/diffusion_pytorch_model.safetensors", 167_666_902,
            "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3"),
    SIGHT("dino_v3_vit_h.safetensors", "https://huggingface.co/VAST-AI/TripoSplat/resolve/56a96e603204ec410c4da60c13ea4fa09a2169a9/clip_vision/dino_v3_vit_h.safetensors", 1_681_247_696,
            "a29ef35101a16966972a0d50732a6f3a608ff7cfffb2afa9bbe9007cb842cc53"),
    SCULPTOR("triposplat_fp16.safetensors", "https://huggingface.co/VAST-AI/TripoSplat/resolve/56a96e603204ec410c4da60c13ea4fa09a2169a9/diffusion_models/triposplat_fp16.safetensors", 741_106_994,
            "c870b97ac1d6bc9177608a5ec625e19ef9f3c5019aa68f64b0fb7803abcd6d20"),
    CASTER("triposplat_vae_decoder_fp16.safetensors", "https://huggingface.co/VAST-AI/TripoSplat/resolve/56a96e603204ec410c4da60c13ea4fa09a2169a9/vae/triposplat_vae_decoder_fp16.safetensors", 576_148_442,
            "ed0d0c3d43b599e326845d0ec70f3cf77be9a55e2d97627ac3b34d2830763cc8");

    /** What a picture needs. */
    static final java.util.List<Files> TO_PAINT = java.util.List.of(PAINTER, DEVELOPER, TOKENIZER, READER);

    /** What MOSS-Image needs besides the {@link #DEVELOPER}. */
    static final java.util.List<Files> TO_PAINT_WITH_MOSS = java.util.List.of(MOSS, MOSS_STEPS, MOSS_READER);

    /** What FLUX.3 needs besides the {@link #DEVELOPER} and the {@link #TOKENIZER}, which it has in common with FLUX.2. */
    static final java.util.List<Files> TO_PAINT_WITH_FLUX_3 = java.util.List.of(FLUX_3, FLUX_3_READER);

    /** What an enlargement needs. */
    static final java.util.List<Files> TO_ENLARGE = java.util.List.of(ENLARGER, SCANNER);

    /** What a thing in space needs besides {@link #TO_PAINT}. */
    static final java.util.List<Files> TO_SCULPT = java.util.List.of(SIGHT, SCULPTOR, CASTER);

    private static final Path FOLDER = Path.of(System.getenv().getOrDefault("DARKROOM_FOLDER", Path.of(System.getProperty("user.home"), ".cache", "darkroom").toString()));

    private final String name;
    private final URI from;
    private final long size;
    private final String sha256;

    Files(String name, String from, long size, String sha256) {
        this.name = name;
        this.from = URI.create(from);
        this.size = size;
        this.sha256 = sha256;
    }

    Path path() {
        // Quarkus LangChain4j may have fetched the same language model for another demo
        Path other = Path.of(System.getProperty("user.home"), ".langchain4j", "models", "unsloth_Qwen3-4B-GGUF", name);
        return this == READER && java.nio.file.Files.exists(other) && other.toFile().length() == size ? other : FOLDER.resolve(name);
    }

    boolean there() {
        try {
            return java.nio.file.Files.size(path()) == size;
        } catch (IOException e) {
            return false;
        }
    }

    /** @param progress hears how much of the file is there, from 0 to 1. An interrupted download continues. */
    synchronized Path get(DoubleConsumer progress) throws IOException, InterruptedException {
        Path file = path();
        if (there()) {
            return file;
        }
        java.nio.file.Files.createDirectories(FOLDER);
        Path part = file.resolveSibling(name + ".part");
        long have = java.nio.file.Files.exists(part) ? java.nio.file.Files.size(part) : 0;
        if (have >= size) {
            java.nio.file.Files.delete(part);
            have = 0;
        }
        long free = java.nio.file.Files.getFileStore(FOLDER).getUsableSpace();
        if (free < size - have) {
            throw new IOException(String.format(java.util.Locale.ROOT, "%s needs %.1f GB more in %s, and only %.1f GB are free", name, (size - have) / 1e9, FOLDER, free / 1e9));
        }
        fetch(from, part, size, progress, 2000, 60_000);
        if (!sha256.equals(sha256(part))) {
            java.nio.file.Files.delete(part);
            throw new IOException("the download of " + name + " is damaged, or the file has changed; start again");
        }
        java.nio.file.Files.move(part, file, StandardCopyOption.REPLACE_EXISTING);
        return file;
    }

    /**
     * Downloads the rest of a file. When the connection breaks, or nothing arrives for a while, it goes on where it was; it gives up after eight tries
     * in a row that brought nothing.
     *
     * @param pause   milliseconds before the second try; later ones wait longer, up to 15 times this
     * @param silence milliseconds without data after which the connection counts as broken
     */
    static void fetch(URI from, Path part, long size, DoubleConsumer progress, long pause, long silence) throws IOException, InterruptedException {
        int failed = 0;
        for (long have = length(part); have < size; have = length(part)) {
            try {
                rest(from, part, have, size, progress, silence);
            } catch (Refused e) {
                throw e;
            } catch (IOException e) {
                failed = length(part) > have ? 1 : failed + 1;
                if (failed >= 8) {
                    throw e;
                }
                Thread.sleep(pause * Math.min(15, 1L << failed - 1));
            }
        }
    }

    /** The server answered, and another try would not help. */
    private static final class Refused extends IOException {

        Refused(String message) {
            super(message);
        }
    }

    private static long length(Path part) throws IOException {
        return java.nio.file.Files.exists(part) ? java.nio.file.Files.size(part) : 0;
    }

    private static void rest(URI from, Path part, long have, long size, DoubleConsumer progress, long silence) throws IOException, InterruptedException {
        var client = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).connectTimeout(java.time.Duration.ofMillis(silence)).build();
        var last = new java.util.concurrent.atomic.AtomicLong(System.nanoTime());
        // closing the client ends a read that waits for ever
        Thread guard = Thread.ofVirtual().start(() -> {
            try {
                while (System.nanoTime() - last.get() < silence * 1_000_000) {
                    Thread.sleep(Math.max(1, silence / 10));
                }
                client.shutdownNow();
            } catch (InterruptedException e) {
                // the download has ended
            }
        });
        try {
            var request = HttpRequest.newBuilder(from).header("Range", "bytes=" + have + "-").header("User-Agent", "darkroom/1.0").build();
            var response = client.send(request, HttpResponse.BodyHandlers.ofInputStream());
            int status = response.statusCode();
            if (status >= 500 || status == 429) {
                throw new IOException("the server answers HTTP " + status);
            } else if (status != 206 && status != 200) {
                throw new Refused("the server answers HTTP " + status);
            }
            have = status == 206 ? have : 0;
            try (InputStream in = response.body();
                    var out = java.nio.file.Files.newOutputStream(part, StandardOpenOption.CREATE, have > 0 ? StandardOpenOption.APPEND : StandardOpenOption.TRUNCATE_EXISTING)) {
                var buffer = new byte[1 << 16];
                for (int n = in.read(buffer); n >= 0; n = in.read(buffer)) {
                    last.set(System.nanoTime());
                    out.write(buffer, 0, n);
                    have += n;
                    progress.accept((double) have / size);
                }
            }
        } finally {
            guard.interrupt();
            client.shutdownNow();
        }
    }

    long size() {
        return size;
    }

    private static String sha256(Path file) throws IOException {
        try (var in = java.nio.file.Files.newInputStream(file)) {
            var digest = MessageDigest.getInstance("SHA-256");
            var buffer = new byte[1 << 16];
            for (int n = in.read(buffer); n >= 0; n = in.read(buffer)) {
                digest.update(buffer, 0, n);
            }
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}

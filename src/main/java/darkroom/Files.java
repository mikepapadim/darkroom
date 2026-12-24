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

/** What is downloaded once: 5.3 GB of networks, and 2.7 GB for the writer when it is first asked. Every file is pinned by its SHA-256. */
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
            "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4");

    /** What a picture needs. */
    static final java.util.List<Files> TO_PAINT = java.util.List.of(PAINTER, DEVELOPER, TOKENIZER, READER);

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
        try (var client = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build()) {
            var request = HttpRequest.newBuilder(from).header("Range", "bytes=" + have + "-").header("User-Agent", "darkroom/1.0").build();
            var response = client.send(request, HttpResponse.BodyHandlers.ofInputStream());
            if (response.statusCode() != 206 && response.statusCode() != 200) {
                throw new IOException(name + " could not be downloaded: HTTP " + response.statusCode());
            }
            have = response.statusCode() == 206 ? have : 0;
            try (InputStream in = response.body();
                    var out = java.nio.file.Files.newOutputStream(part, StandardOpenOption.CREATE, have > 0 ? StandardOpenOption.APPEND : StandardOpenOption.TRUNCATE_EXISTING)) {
                var buffer = new byte[1 << 16];
                for (int n = in.read(buffer); n >= 0; n = in.read(buffer)) {
                    out.write(buffer, 0, n);
                    have += n;
                    progress.accept((double) have / size);
                }
            }
        }
        if (!sha256.equals(sha256(part))) {
            java.nio.file.Files.delete(part);
            throw new IOException("the download of " + name + " is damaged, or the file has changed; start again");
        }
        java.nio.file.Files.move(part, file, StandardCopyOption.REPLACE_EXISTING);
        return file;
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

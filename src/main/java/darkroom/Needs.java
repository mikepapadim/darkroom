package darkroom;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;

/** What this computer must have, looked at before 5.3 GB are downloaded. */
final class Needs {

    private Needs() {
    }

    /** What is missing, in words for the page, or nothing. */
    static String missing() {
        String system = System.getProperty("os.name");
        String chip = System.getProperty("os.arch");
        if (Mac.HERE) {
            return chip.equals("aarch64") ? "" : "Darkroom needs a Mac with an Apple chip (M1 or newer), and a Java for it; this Java is for " + chip + ".";
        }
        if (!(system.equals("Linux") || Windows.HERE) || !chip.equals("amd64")) {
            return "Darkroom only runs on Linux and Windows with an x86-64 processor and on Macs with an Apple chip so far; this is " + system + " on " + chip + ".";
        }
        if (cards() < 1) {
            return "Darkroom needs an NVIDIA GPU with 8 GB of memory, and found none. If there is one, install NVIDIA's driver, and check that the command nvidia-smi shows it.";
        }
        if (!toolkit()) {
            if (Windows.HERE) {
                return "Darkroom needs NVIDIA's CUDA toolkit, version 12.6 or newer, and did not find it (cublas64_13.dll or cublas64_12.dll). Install it from developer.nvidia.com/cuda-downloads, check that its folder bin\\x64 or bin is in the PATH, then start Darkroom again from a new terminal.";
            }
            return "Darkroom needs NVIDIA's CUDA toolkit, version 12.6 or newer, and did not find it (libcublas.so). Install it from developer.nvidia.com/cuda-downloads, then start Darkroom again.";
        }
        return "";
    }

    /** How many GPUs the driver offers to CUDA. */
    private static int cards() {
        try (Arena arena = Arena.ofConfined()) {
            var driver = SymbolLookup.libraryLookup(Windows.HERE ? "nvcuda.dll" : "libcuda.so.1", Arena.global());
            var linker = Linker.nativeLinker();
            int started = (int) linker.downcallHandle(driver.findOrThrow("cuInit"), FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT)).invokeExact(0);
            var count = arena.allocate(ValueLayout.JAVA_INT);
            int asked = (int) linker.downcallHandle(driver.findOrThrow("cuDeviceGetCount"), FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS)).invokeExact(count);
            return started == 0 && asked == 0 ? count.get(ValueLayout.JAVA_INT, 0) : 0;
        } catch (Throwable e) {
            return 0;
        }
    }

    /** Whether the system finds the library, or a toolkit is at one of the usual places, where TornadoVM may look too. On Windows, it only looks in the PATH. */
    private static boolean toolkit() {
        for (String name : Windows.HERE ? List.of("cublas64_13.dll", "cublas64_12.dll") : List.of("libcublas.so.13", "libcublas.so.12", "libcublas.so")) {
            try {
                SymbolLookup.libraryLookup(name, Arena.global());
                return true;
            } catch (IllegalArgumentException e) {
                // the next name
            }
        }
        return !Windows.HERE && Stream.of(System.getenv("CUDA_HOME"), System.getenv("CUDA_PATH"), "/usr/local/cuda", "/opt/cuda").anyMatch(folder -> folder != null && java.nio.file.Files.isDirectory(Path.of(folder)));
    }
}

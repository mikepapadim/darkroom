package darkroom;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.regex.Pattern;

/** What Windows, and NVIDIA's driver for it, tell about the computer. */
final class Windows {

    static final boolean HERE = System.getProperty("os.name").startsWith("Windows");

    /** Where the installer puts cuDNN 9, such as v9.29/bin/13.5/x64: its own version, and that of CUDA. */
    private static final Pattern CUDNN = Pattern.compile("v9\\.(\\d+)[^/]*/bin/(\\d+)[^/]*(/x64)?/cudnn64_9\\.dll");

    private Windows() {
    }

    /**
     * Lets TornadoVM find cuDNN, which it looks for by name only: the installer puts it in a folder of its own, and does not add that to the PATH.
     * One that is in the PATH stays the one to use. Without cuDNN, developing takes the slow way.
     */
    static void findCudnn() {
        if (loads("cudnn64_9.dll")) {
            return;
        }
        String cuda = loads("cublas64_13.dll") ? "13" : "12"; // in the order of TornadoVM
        String folder = cudnn(Path.of(System.getenv().getOrDefault("ProgramFiles", "C:\\Program Files"), "NVIDIA", "CUDNN"), cuda);
        if (folder.isEmpty()) {
            return;
        }
        try (Arena arena = Arena.ofConfined()) {
            var kernel = SymbolLookup.libraryLookup("kernel32.dll", Arena.global());
            var add = Linker.nativeLinker().downcallHandle(kernel.findOrThrow("SetDllDirectoryW"), FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
            int added = (int) add.invokeExact(arena.allocateFrom(folder, java.nio.charset.StandardCharsets.UTF_16LE));
        } catch (Throwable e) {
            // then without it
        }
    }

    /** The folder of the newest cuDNN 9 for this version of CUDA, or nothing. */
    static String cudnn(Path installed, String cuda) {
        String folder = "";
        int newest = -1;
        try (var files = java.nio.file.Files.walk(installed, 5)) {
            for (Path file : (Iterable<Path>) files::iterator) {
                var found = CUDNN.matcher(installed.relativize(file).toString().replace('\\', '/'));
                if (found.matches() && found.group(2).equals(cuda) && Integer.parseInt(found.group(1)) > newest) {
                    newest = Integer.parseInt(found.group(1));
                    folder = file.getParent().toString();
                }
            }
        } catch (IOException | UncheckedIOException e) {
            // not installed there
        }
        return folder;
    }

    private static boolean loads(String library) {
        try {
            SymbolLookup.libraryLookup(library, Arena.global());
            return true;
        } catch (IllegalArgumentException e) {
            return false;
        }
    }

    /** The name of the first NVIDIA GPU, or nothing. */
    static String card() {
        try (Arena arena = Arena.ofConfined()) {
            var library = SymbolLookup.libraryLookup("nvml.dll", Arena.global());
            var linker = Linker.nativeLinker();
            int started = (int) linker.downcallHandle(library.findOrThrow("nvmlInit_v2"), FunctionDescriptor.of(ValueLayout.JAVA_INT)).invokeExact();
            if (started != 0) {
                return "";
            }
            MemorySegment card = arena.allocate(ValueLayout.ADDRESS);
            int found = (int) linker.downcallHandle(library.findOrThrow("nvmlDeviceGetHandleByIndex_v2"),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS)).invokeExact(0, card);
            if (found != 0) {
                return "";
            }
            MemorySegment name = arena.allocate(96);
            int named = (int) linker.downcallHandle(library.findOrThrow("nvmlDeviceGetName"),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT))
                    .invokeExact(card.get(ValueLayout.ADDRESS, 0), name, 96);
            return named == 0 ? name.getString(0) : "";
        } catch (Throwable e) { // no such driver: the page just says GPU
            return "";
        }
    }

    /** Memory of this process in bytes: its working set, as in the Task Manager; not a number when unknown. */
    static double resident() {
        try (Arena arena = Arena.ofConfined()) {
            var kernel = SymbolLookup.libraryLookup("kernel32.dll", Arena.global());
            var ask = Linker.nativeLinker().downcallHandle(kernel.findOrThrow("K32GetProcessMemoryInfo"),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT));
            MemorySegment counters = arena.allocate(72, 8); // PROCESS_MEMORY_COUNTERS, which starts with its own size
            counters.set(ValueLayout.JAVA_INT, 0, 72);
            int answered = (int) ask.invokeExact(MemorySegment.ofAddress(-1), counters, 72); // -1 stands for this process
            return answered == 0 ? Double.NaN : counters.get(ValueLayout.JAVA_LONG, 16);
        } catch (Throwable e) {
            return Double.NaN;
        }
    }
}

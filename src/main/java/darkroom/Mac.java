package darkroom;

import java.io.IOException;
import java.util.regex.Pattern;

/** What macOS tells about the computer, through two of its own programs. */
final class Mac {

    static final boolean HERE = System.getProperty("os.name").startsWith("Mac");

    private static final Pattern LOAD = Pattern.compile("\"Device Utilization %\"=(\\d+)");
    private static final Pattern MEMORY = Pattern.compile("\"In use system memory\"=(\\d+)");

    /**
     * What all programs together use; not a number when unknown.
     *
     * @param load   from 0 to 1
     * @param memory in bytes
     */
    record Gpu(double load, double memory) {
    }

    private static Gpu last = new Gpu(Double.NaN, Double.NaN);
    private static long asked;

    private Mac() {
    }

    /** The name of the chip, such as Apple M3 Pro, or nothing. */
    static String chip() {
        return says("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string").strip();
    }

    /** Asks at most twice a second: the page reads each number by itself. */
    static synchronized Gpu gpu() {
        long now = System.nanoTime();
        if (asked == 0 || now - asked > 500_000_000) {
            last = gpu(says("/usr/sbin/ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"));
            asked = now;
        }
        return last;
    }

    static Gpu gpu(String registry) {
        return new Gpu(number(LOAD, registry) / 100, number(MEMORY, registry));
    }

    /** Memory of this process in bytes, with what it has on the GPU. */
    static double resident() {
        String kilobytes = says("/bin/ps", "-o", "rss=", "-p", String.valueOf(ProcessHandle.current().pid())).strip();
        return kilobytes.isEmpty() ? Double.NaN : Long.parseLong(kilobytes) * 1024.0;
    }

    private static double number(Pattern pattern, String text) {
        var found = pattern.matcher(text);
        return found.find() ? Double.parseDouble(found.group(1)) : Double.NaN;
    }

    private static String says(String... command) {
        try {
            var process = new ProcessBuilder(command).redirectError(ProcessBuilder.Redirect.DISCARD).start();
            process.getOutputStream().close();
            return new String(process.getInputStream().readAllBytes(), java.nio.charset.StandardCharsets.UTF_8);
        } catch (IOException e) {
            return "";
        }
    }
}

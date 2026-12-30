package darkroom;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.management.ManagementFactory;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.function.ToDoubleFunction;

import org.jboss.logging.Logger;

import ai.beestream.jitnn.JitnnRuntime;
import io.micrometer.core.instrument.FunctionCounter;
import io.micrometer.core.instrument.Gauge;
import io.micrometer.core.instrument.MeterRegistry;
import io.quarkus.runtime.StartupEvent;
import io.quarkus.vertx.http.HttpServerStart;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.event.Observes;
import jakarta.enterprise.event.ObservesAsync;

/** Adds the GPU, the memory of the process and the time of each step to the metrics that Quarkus shows at /q/metrics. */
@ApplicationScoped
public class Monitor {

    private static final Logger LOG = Logger.getLogger("Darkroom");

    private final MeterRegistry registry;
    private MethodHandle load;
    private MethodHandle memory;
    private MethodHandle temperature;
    private MethodHandle power;
    private MethodHandle energy;
    private MemorySegment card;

    private volatile double lastStep = Double.NaN;
    private volatile double lastEnergy = Double.NaN;
    private volatile long plans;
    private volatile long launches;

    Monitor(MeterRegistry registry) {
        this.registry = registry;
    }

    void start(@Observes StartupEvent event) {
        gauge("darkroom.process.memory", "bytes", "Memory of the whole Java process", m -> resident());
        gauge("darkroom.paint.step.last", "seconds", "Time of the last step of painting", m -> m.lastStep);
        FunctionCounter.builder("darkroom.gpu.plans.compiled", this, m -> m.plans).description("Plans of kernels that jitNN made from Java for the GPU").register(registry);
        FunctionCounter.builder("darkroom.gpu.kernel.launches", this, m -> m.launches).description("Kernels compiled from Java that ran on the GPU").register(registry);
        if (Mac.HERE) { // without the rights of the administrator, macOS does not tell the heat and the power
            gauge("darkroom.gpu.load", "ratio", "How busy the GPU is, with all programs", m -> Mac.gpu().load());
            gauge("darkroom.gpu.memory.used", "bytes", "Memory that the GPU uses, for all programs", m -> Mac.gpu().memory());
            gauge("darkroom.gpu.memory.total", "bytes", "Memory of the computer, which the GPU shares", m -> memoryOfComputer());
            return;
        }
        try {
            open();
        } catch (Throwable e) { // the page then leaves the GPU out
            LOG.infof("no numbers about the GPU: %s", e.getMessage());
            return;
        }
        gauge("darkroom.gpu.load", "ratio", "How busy the GPU is, with all programs", m -> m.read(m.load, 8, 0) / 100);
        gauge("darkroom.gpu.memory.used", "bytes", "Memory of the GPU in use, by all programs", m -> m.read(m.memory, 24, 16));
        gauge("darkroom.gpu.memory.total", "bytes", "Memory of the GPU", m -> m.read(m.memory, 24, 0));
        gauge("darkroom.gpu.temperature", "celsius", "Temperature of the GPU", m -> m.read(m.temperature, 4, 0));
        gauge("darkroom.gpu.power", "watts", "Power the GPU draws", m -> m.read(m.power, 4, 0) / 1000);
        gauge("darkroom.picture.energy", "joules", "Energy the GPU took for one picture, with all programs", m -> m.lastEnergy);
    }

    /** The page can be opened: how long that took, and what kind of start it was. */
    void opened(@ObservesAsync HttpServerStart event) {
        var machine = ManagementFactory.getRuntimeMXBean();
        double seconds = machine.getUptime() / 1000.0;
        String mode = mode(System.getProperty("org.graalvm.nativeimage.imagecode"), machine.getInputArguments(), System.getProperty("java.vm.info", ""));
        Gauge.builder("darkroom.start", () -> seconds).baseUnit("seconds").tag("mode", mode).description("From the start of the process until the page could be opened").register(registry);
    }

    /** A cache that does not belong to this JVM is left out without an error; then it shares no classes. */
    static String mode(String image, List<String> options, String about) {
        if (image != null) {
            return "native";
        }
        return options.stream().anyMatch(option -> option.startsWith("-XX:AOTCache=")) && about.contains("sharing") ? "Leyden" : "JVM";
    }

    /** Remembers how long a step took, and what did it. */
    void took(String step, String library, String processor, long nanos) {
        registry.timer("darkroom.step", "step", step, "library", library, "processor", processor).record(Duration.ofNanos(nanos));
        if (processor.equals("GPU")) {
            count();
        }
    }

    /** Remembers how long one step of painting took, from noise towards the picture. */
    void stepped(long nanos) {
        lastStep = nanos / 1e9;
        count();
    }

    /** Only for the thread of the GPU: jitNN may answer others only after the kernels that are running. */
    private void count() {
        plans = JitnnRuntime.planStats()[0];
        launches = JitnnRuntime.trafficStats()[1];
    }

    /** What the GPU has used since its driver was loaded, in joules; not a number when unknown. */
    double energy() {
        return energy == null ? Double.NaN : read(energy, 16, 0) / 1000;
    }

    /** Remembers the energy of pictures that were made together. */
    void used(double joules, int pictures) {
        lastEnergy = joules / pictures;
    }

    /** Memory of the GPU that nothing uses, in bytes; not a number when unknown. */
    double free() {
        return memory == null ? Double.NaN : read(memory, 24, 8);
    }

    void pictures(java.util.concurrent.atomic.AtomicLong waiting) {
        Gauge.builder("darkroom.pictures.waiting", waiting, java.util.concurrent.atomic.AtomicLong::get).description("Pictures in the making or waiting").register(registry);
    }

    private void gauge(String name, String unit, String description, ToDoubleFunction<Monitor> value) {
        Gauge.builder(name, this, value).baseUnit(unit).description(description).strongReference(true).register(registry);
    }

    /** NVIDIA's management library, which comes with the driver. */
    private void open() throws Throwable {
        var library = SymbolLookup.libraryLookup(Windows.HERE ? "nvml.dll" : "libnvidia-ml.so.1", Arena.global());
        var linker = Linker.nativeLinker();
        var one = FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
        check((int) linker.downcallHandle(library.findOrThrow("nvmlInit_v2"), FunctionDescriptor.of(ValueLayout.JAVA_INT)).invokeExact());
        var find = linker.downcallHandle(library.findOrThrow("nvmlDeviceGetHandleByIndex_v2"), FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
        MemorySegment pointer = Arena.global().allocate(ValueLayout.ADDRESS);
        check((int) find.invokeExact(0, pointer));
        card = pointer.get(ValueLayout.ADDRESS, 0);
        load = linker.downcallHandle(library.findOrThrow("nvmlDeviceGetUtilizationRates"), one);
        memory = linker.downcallHandle(library.findOrThrow("nvmlDeviceGetMemoryInfo"), one);
        power = linker.downcallHandle(library.findOrThrow("nvmlDeviceGetPowerUsage"), one);
        energy = library.find("nvmlDeviceGetTotalEnergyConsumption").map(address -> linker.downcallHandle(address, one)).orElse(null);
        var sensor = linker.downcallHandle(library.findOrThrow("nvmlDeviceGetTemperature"),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
        temperature = java.lang.invoke.MethodHandles.insertArguments(sensor, 1, 0);
    }

    private static void check(int status) {
        if (status != 0) {
            throw new IllegalStateException("NVML answers " + status);
        }
    }

    /** One number out of what a function fills in: 64 bits from the memory's 24 bytes and the energy's 16, of which it fills 8, else 32. */
    private double read(MethodHandle function, int bytes, int offset) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment answer = arena.allocate(bytes, 8);
            if ((int) function.invokeExact(card, answer) != 0) {
                return Double.NaN;
            }
            return bytes >= 16 ? answer.get(ValueLayout.JAVA_LONG, offset) : answer.get(ValueLayout.JAVA_INT, offset);
        } catch (Throwable e) {
            return Double.NaN;
        }
    }

    private static double memoryOfComputer() {
        return ((com.sun.management.OperatingSystemMXBean) java.lang.management.ManagementFactory.getOperatingSystemMXBean()).getTotalMemorySize();
    }

    /** What Linux, macOS or Windows says the process holds, inside and outside of the Java heap. */
    private static double resident() {
        if (Mac.HERE) {
            return Mac.resident();
        }
        if (Windows.HERE) {
            return Windows.resident();
        }
        try {
            for (String line : java.nio.file.Files.readAllLines(Path.of("/proc/self/status"))) {
                if (line.startsWith("VmRSS:")) {
                    return Long.parseLong(line.replaceAll("\\D", "")) * 1024.0;
                }
            }
        } catch (IOException e) {
            // not Linux
        }
        return Double.NaN;
    }
}

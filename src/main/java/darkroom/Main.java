package darkroom;

import io.quarkus.runtime.Quarkus;
import io.quarkus.runtime.annotations.QuarkusMain;

@QuarkusMain
public class Main {

    public static void main(String[] args) {
        // before the first use of the GPU
        if (Windows.HERE) {
            Windows.findCudnn();
        }
        System.getProperties().putIfAbsent("tornado.device.memory", System.getenv().getOrDefault("GPU_MEMORY", "6GB"));
        System.getProperties().putIfAbsent("jitnn.native", Mac.HERE ? "off" : "auto"); // on a Mac, Metal.java has the kernels
        System.getProperties().putIfAbsent("java.awt.headless", "true");
        Quarkus.run(args);
    }
}

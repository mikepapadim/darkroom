///usr/bin/env -S -u TORNADOVM_HOME jbang "$0" "$@" ; exit $?
//JAVA 25+
//DESCRIPTION Darkroom: type an idea, get a photograph, in Java on the GPU
//DEPS io.quarkus:quarkus-bom:4.0.1@pom
//DEPS io.quarkus:quarkus-rest-jackson
//DEPS io.quarkus:quarkus-micrometer-registry-prometheus
//DEPS io.github.beehive-lab:tornado-api:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-runtime:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-drivers-cuda:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-cublas:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-cudnn:8.3.1-jdk22plus
//DEPS ai.beestream:jitnn-core:0.3.0
//DEPS ai.beestream:jitnn-nn:0.3.0
//DEPS ai.beestream:jitnn-gguf:0.3.0
//DEPS com.qxotic:jinfer-langchain4j:0.4.1
//DEPS com.qxotic:jinfer-qwen35:0.4.1
//DEPS com.qxotic:jam-native:0.4.1
//SOURCES src/main/java/darkroom/Developer.java
//SOURCES src/main/java/darkroom/Files.java
//SOURCES src/main/java/darkroom/Frame.java
//SOURCES src/main/java/darkroom/Kernels.java
//SOURCES src/main/java/darkroom/Monitor.java
//SOURCES src/main/java/darkroom/Painter.java
//SOURCES src/main/java/darkroom/Preview.java
//SOURCES src/main/java/darkroom/Print.java
//SOURCES src/main/java/darkroom/PromptReader.java
//SOURCES src/main/java/darkroom/Studio.java
//SOURCES src/main/java/darkroom/Weights.java
//SOURCES src/main/java/darkroom/Writer.java
//SOURCES src/main/java/darkroom/Main.java
//FILES application.properties=src/main/resources/application.properties
//FILES preview.txt=src/main/resources/preview.txt
//FILES META-INF/resources/jinfer.png=src/main/resources/META-INF/resources/jinfer.png
//FILES META-INF/resources/jitnn.svg=src/main/resources/META-INF/resources/jitnn.svg
//FILES META-INF/resources/tornadovm.png=src/main/resources/META-INF/resources/tornadovm.png
//FILES META-INF/resources/figtree.woff2=src/main/resources/META-INF/resources/figtree.woff2
//FILES META-INF/resources/index.html=src/main/resources/META-INF/resources/index.html
//RUNTIME_OPTIONS --add-opens=java.base/java.lang=ALL-UNNAMED --enable-native-access=ALL-UNNAMED --add-modules=jdk.incubator.vector -Xmx12g -XX:MaxDirectMemorySize=24g -XX:+UnlockExperimentalVMOptions -XX:+IgnoreUnrecognizedVMOptions -XX:-EnableJVMCI

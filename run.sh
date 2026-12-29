#!/usr/bin/env bash
# Builds and starts Darkroom on http://localhost:8104
#   ./run.sh           on the JVM
#   ./run.sh leyden    on the JVM, with what an earlier start loaded and linked kept in a file (Project Leyden, JDK 25 or newer)
#   ./run.sh native    as a program of its own, without a JVM (GraalVM 25.0.4 or newer, in GRAALVM_HOME or JAVA_HOME)
set -euo pipefail
cd "$(dirname "$0")"
unset TORNADOVM_HOME

build() { # <what it makes> <options of Maven...>
    local made=$1; shift
    mkdir -p target
    if [ ! -f "$made" ] || [ -n "$(find src pom.xml -newer "$made")" ]; then
        ./mvnw -q -B package -DskipTests "$@" >target/build.log 2>&1 || { cat target/build.log >&2; exit 1; }
        touch "$made"
    fi
}

java=${JAVA_HOME:+$JAVA_HOME/bin/}java
device=cuda
[ "$(uname)" = Darwin ] && device=metal
[[ $(uname) = MINGW* && ${1:-jvm} =~ ^(leyden|native)$ ]] && { echo "$1 does not work on Windows so far. Use ./run.sh" >&2; exit 1; }
options=(-Xmx12g -XX:MaxDirectMemorySize=24g --enable-native-access=ALL-UNNAMED --add-modules=jdk.incubator.vector
    -XX:+UnlockExperimentalVMOptions -XX:-EnableJVMCI -Djitnn.backend=tornado -Djitnn.device=$device)

case ${1:-jvm} in
jvm)
    build target/quarkus-app/quarkus-run.jar
    exec "$java" "${options[@]}" ${JAVA_OPTS:-} -jar target/quarkus-app/quarkus-run.jar
    ;;
leyden)
    build target/leyden/quarkus-run.jar -Dquarkus.package.jar.type=aot-jar -Dquarkus.package.output-directory=leyden
    cd target/leyden
    "$java" -version 2>jdk.now
    if [ ! -f app.aot ] || [ quarkus-run.jar -nt app.aot ] || ! cmp -s jdk.now jdk.trained; then
        echo "Starting once to learn what Darkroom loads"
        rm -f app.aot
        PORT=${TRAINING_PORT:-8194} "$java" "${options[@]}" -XX:AOTCacheOutput=app.aot -jar quarkus-run.jar >training.log 2>&1 &
        training=$!
        for _ in $(seq 100); do
            curl -sf "localhost:${TRAINING_PORT:-8194}/api/status" >/dev/null && break
            sleep 0.1
        done
        for page in "" api/pictures q/metrics; do curl -sf "localhost:${TRAINING_PORT:-8194}/$page" >/dev/null || true; done
        kill $training
        wait $training || true
        [ -f app.aot ] || { cat training.log >&2; exit 1; }
        mv jdk.now jdk.trained
    fi
    exec "$java" "${options[@]}" -XX:AOTCache=app.aot ${JAVA_OPTS:-} -jar quarkus-run.jar
    ;;
native)
    [ $device = cuda ] || { echo "The native image is only for Linux so far. On a Mac, use ./run.sh or ./run.sh leyden" >&2; exit 1; }
    build target/darkroom-0.1.0-runner -Dnative
    exec target/darkroom-0.1.0-runner -Djitnn.backend=tornado -Djitnn.device=cuda ${JAVA_OPTS:-}
    ;;
*)
    sed -n '2,5s/^# *//p' "$0" >&2
    exit 2
    ;;
esac

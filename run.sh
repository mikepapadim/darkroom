#!/usr/bin/env bash
# Builds and starts Darkroom on http://localhost:8104
set -euo pipefail
cd "$(dirname "$0")"
unset TORNADOVM_HOME
app=target/quarkus-app/quarkus-run.jar
if [ ! -f $app ] || [ -n "$(find src pom.xml -newer $app)" ]; then
    ./mvnw -q -B package -DskipTests >target/build.log 2>&1 || { cat target/build.log >&2; exit 1; }
fi
exec "${JAVA_HOME:+$JAVA_HOME/bin/}java" -Xmx12g -XX:MaxDirectMemorySize=24g --enable-native-access=ALL-UNNAMED --add-modules=jdk.incubator.vector \
    -XX:+UnlockExperimentalVMOptions -XX:-EnableJVMCI -Djitnn.backend=tornado -Djitnn.device=cuda ${JAVA_OPTS:-} -jar $app

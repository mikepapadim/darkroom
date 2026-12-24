#!/bin/bash
# Compares the Java networks with the reference numbers. On the CPU, unless BACKEND=tornado.
cd "$(dirname "$0")" || exit 1
[ "${BACKEND:-cpu}" = cpu ] && export CUDA_VISIBLE_DEVICES=
exec nice java -Xmx20g -XX:MaxDirectMemorySize=20g --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED \
    -Djitnn.backend="${BACKEND:-cpu}" $OPT -cp "target/classes:$(cat target/cp.txt)" darkroom.Check "$@"

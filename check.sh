#!/bin/bash
# Compares the Java networks with the reference numbers. On the CPU, unless BACKEND=tornado.
# usage: check.sh text look change wide paint develop moss-text moss-look moss-paint flux3-text flux3-paint flux3-change sight patches sculpt cast
# Before the first time:
#   ./mvnw compile dependency:build-classpath -Dmdep.outputFile=target/cp.txt
#   check/refenv: a Python environment with diffusers, transformers, gguf and accelerate
#   check/weights: klein-q4km.gguf and vae.safetensors, the files of ~/.cache/darkroom under these names
#   check/ref/tok, cfg and vae: the tokenizer, and the config.json of transformer and vae, from black-forest-labs/FLUX.2-klein-4B
#   refenv/bin/python ref/ref.py text, then look, then change, then develop, then wide
#   for moss-text, moss-look and moss-paint: ref/moss.py text, then paint; ref/moss needs the files that it names
#   for sight, patches, sculpt and cast, on an NVIDIA GPU: ref/object.py, which says what it needs; then
#   BACKEND=tornado OPT='-Djitnn.device=cuda -Djitnn.native=auto -Dtornado.device.memory=6GB' ./check.sh sight patches sculpt cast
# On the GPU of a Mac: BACKEND=tornado OPT='-Djitnn.native=off -Dtornado.device.memory=6GB' ./check.sh ...
cd "$(dirname "$0")" || exit 1
[ "${BACKEND:-cpu}" = cpu ] && export CUDA_VISIBLE_DEVICES=
exec nice java -Xmx30g -XX:MaxDirectMemorySize=30g --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED \
    -Djitnn.backend="${BACKEND:-cpu}" $OPT -cp "target/classes:$(cat target/cp.txt)" darkroom.Check "$@"

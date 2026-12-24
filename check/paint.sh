#!/bin/bash
# Reference pictures from stable-diffusion.cpp, on the CPU only.
# usage: paint.sh <first> <last> [size]   (prompts are numbered lines of prompts.txt)
cd "$(dirname "$0")" || exit 1
export CUDA_VISIBLE_DEVICES=
SD=$(find sd -type f -name 'sd-cli' | head -1)
SIZE=${3:-1024}
for i in $(seq "$1" "$2"); do
    prompt=$(sed -n "${i}p" prompts.txt)
    start=$(date +%s)
    LD_LIBRARY_PATH=$(dirname "$SD") nice "$SD" \
        --diffusion-model weights/klein-q4km.gguf \
        --vae weights/vae.safetensors \
        --llm "$HOME/.langchain4j/models/unsloth_Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf" \
        --cfg-scale 1 --steps 4 --seed 7 -W "$SIZE" -H "$SIZE" -t 12 \
        -p "$prompt" -o "out/$i-$SIZE.png" >"out/$i-$SIZE.log" 2>&1
    echo "picture $i at $SIZE: exit $?, $(($(date +%s) - start)) s"
done

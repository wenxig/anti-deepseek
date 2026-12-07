#!/bin/sh
set -eu
mkdir -p build/bert
base=https://huggingface.co/google-bert/bert-base-chinese/resolve/8f23c25b06e129b6c986331a13d8d025a92cf0ea
curl -fL --retry 2 -r 1609172-66514387 "$base/model.safetensors?part=embedding" -o build/bert/emb.tmp
curl -fL --retry 2 "$base/vocab.txt" -o build/bert/vocab.tmp
mv build/bert/emb.tmp build/bert/emb.f32
mv build/bert/vocab.tmp build/bert/vocab.txt

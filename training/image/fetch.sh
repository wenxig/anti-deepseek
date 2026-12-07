#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
mkdir -p build/image
cd build/image
base=https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523
fetch() {
    if [ -f "$2" ] && echo "$3  $2" | shasum -a 256 -c - >/dev/null; then return; fi
    curl -fLsS --retry 3 "$base/$1" -o "$2.partial"
    echo "$3  $2.partial" | shasum -a 256 -c -
    mv "$2.partial" "$2"
}
fetch onnx/vision_model_quantized.onnx encoder.onnx 583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299
fetch onnx/text_model_quantized.onnx text.onnx 73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a
fetch tokenizer.json tokenizer.json f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd

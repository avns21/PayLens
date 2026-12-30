#!/bin/sh
set -eu
mkdir -p .cache/model
cd .cache/model
download() {
  name=${1##*/}
  curl -fsSL --retry 2 "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/$1" -o "$name.part"
  printf '%s  %s.part\n' "$2" "$name" | shasum -a 256 -c -
  mv "$name.part" "$name"
}
download tokenizer.json be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037
download onnx/model.onnx 6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452

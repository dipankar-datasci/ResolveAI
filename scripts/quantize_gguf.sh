#!/usr/bin/env bash
# Convert a merged Hugging Face model to GGUF and quantize it to Q4_K_M.
#   bash scripts/quantize_gguf.sh outputs/resolvelm-merged outputs/gguf
# Needs git, cmake and a C++ compiler. Check llama.cpp's README if a command has changed.
set -euo pipefail

MERGED="${1:?usage: quantize_gguf.sh <merged_model_dir> [output_dir]}"
OUT="${2:-outputs/gguf}"
LLAMA_DIR="${LLAMA_CPP_DIR:-third_party/llama.cpp}"

mkdir -p "$OUT"

if [ ! -d "$LLAMA_DIR" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi

pip install -r "$LLAMA_DIR/requirements/requirements-convert_hf_to_gguf.txt"

if [ ! -x "$LLAMA_DIR/build/bin/llama-quantize" ]; then
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build"
  cmake --build "$LLAMA_DIR/build" --config Release -j --target llama-quantize
fi

python "$LLAMA_DIR/convert_hf_to_gguf.py" "$MERGED" --outfile "$OUT/resolvelm-f16.gguf" --outtype f16
"$LLAMA_DIR/build/bin/llama-quantize" "$OUT/resolvelm-f16.gguf" "$OUT/resolvelm-q4_k_m.gguf" Q4_K_M

ls -lh "$OUT"
echo "Next: python scripts/evaluate.py --backend llamacpp --gguf $OUT/resolvelm-q4_k_m.gguf ..."

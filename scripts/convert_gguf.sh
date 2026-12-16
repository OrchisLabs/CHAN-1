#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MERGED="${MERGED:-models/qwen-chan-merged}"
OUT="${OUT:-models/qwen-chan-q4_k_m.gguf}"
F16="${F16:-models/qwen-chan-f16.gguf}"
mkdir -p models
if [ ! -d deps/llama.cpp ]; then
  mkdir -p deps
  git clone --depth 1 https://github.com/ggml-org/llama.cpp deps/llama.cpp
fi
if [ ! -x deps/llama-venv/bin/python ]; then
  python3 -m venv deps/llama-venv
fi
PYTHON=deps/llama-venv/bin/python
"$PYTHON" -m pip install -q -U pip
(cd deps/llama.cpp && ../../"$PYTHON" -m pip install -q -r requirements.txt)
"$PYTHON" deps/llama.cpp/convert_hf_to_gguf.py "$MERGED" --outfile "$F16" --outtype f16
cmake -S deps/llama.cpp -B deps/llama.cpp/build -DGGML_NATIVE=OFF
cmake --build deps/llama.cpp/build --target llama-quantize -j"$(nproc)"
QUANT_TYPE="${QUANT_TYPE:-q4_K_M}"
deps/llama.cpp/build/bin/llama-quantize "$F16" "$OUT" "$QUANT_TYPE"
echo "wrote $OUT"

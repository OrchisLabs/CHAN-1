#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi
fi
MERGED="${MERGED:-models/qwen-chan-merged}"
GGUF="${GGUF:-models/qwen-chan-q4_k_m.gguf}"
"$PYTHON" -m chanforge.merge_lora --base "${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}" --adapter "${ADAPTER:-models/qwen-chan-lora}" --out "$MERGED"
if [ ! -f "$GGUF" ]; then
  MERGED="$MERGED" OUT="$GGUF" scripts/convert_gguf.sh
fi
"$PYTHON" -m chanforge.make_ollama --model-dir "$GGUF" --name "${OLLAMA_NAME:-qwen-chan}" --create

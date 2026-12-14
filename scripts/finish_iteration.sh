#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi
fi

NAME="${1:?usage: scripts/finish_iteration.sh <ollama-name> [adapter-dir]}"
ADAPTER="${2:-models/${NAME}-lora}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
MERGED="${MERGED:-models/${NAME}-merged}"
GGUF="${GGUF:-models/${NAME}-q4_k_m.gguf}"

if [ ! -d "$MERGED" ]; then
  "$PYTHON" -m chanforge.merge_lora --base "$BASE_MODEL" --adapter "$ADAPTER" --out "$MERGED"
fi
if [ ! -f "$GGUF" ]; then
  MERGED="$MERGED" OUT="$GGUF" scripts/convert_gguf.sh
fi
"$PYTHON" -m chanforge.make_ollama --model-dir "$GGUF" --name "$NAME" --create

PROMPTS="${PROMPTS:-configs/benchmark_prompts_extended.jsonl}"
TAG="${BENCH_TAG:-$NAME}"
"$PYTHON" -m chanforge.eval_ollama \
  --model "$NAME" \
  --prompts "$PROMPTS" \
  --out "data/processed/benchmark_results_${TAG}.jsonl" \
  --summary-out "data/processed/benchmark_summary_${TAG}.json"
cat "data/processed/benchmark_summary_${TAG}.json"
COMPARE="${BENCH_COMPARE:-data/processed/benchmark_results_v3_extended.jsonl}"
if [ -f "$COMPARE" ]; then
  "$PYTHON" -m chanforge.compare_benchmarks "$COMPARE" "data/processed/benchmark_results_${TAG}.jsonl" | tee "data/processed/benchmark_compare_${TAG}.txt"
fi

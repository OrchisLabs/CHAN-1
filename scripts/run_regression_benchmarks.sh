#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi

MODEL="${1:?usage: scripts/run_regression_benchmarks.sh <ollama-model> [tag]}"
TAG="${2:-$MODEL}"

run_suite() {
  local prompts="$1"
  local suffix="$2"
  "$PYTHON" -m chanforge.eval_ollama \
    --model "$MODEL" \
    --prompts "$prompts" \
    --out "data/processed/benchmark_results_${TAG}_${suffix}.jsonl" \
    --summary-out "data/processed/benchmark_summary_${TAG}_${suffix}.json"
  cat "data/processed/benchmark_summary_${TAG}_${suffix}.json"
}

run_suite configs/benchmark_prompts_extended.jsonl extended
run_suite configs/benchmark_prompts_hard.jsonl hard
run_suite configs/benchmark_prompts_holdout.jsonl holdout
run_suite configs/benchmark_prompts_holdout2.jsonl holdout2
run_suite configs/benchmark_prompts_holdout3.jsonl holdout3
run_suite configs/benchmark_prompts_holdout4.jsonl holdout4
run_suite configs/benchmark_prompts_network.jsonl network

"$PYTHON" -m chanforge.vibe_eval --model "$MODEL" --out "data/processed/vibe_${TAG}.json"
cat "data/processed/vibe_${TAG}.json" | "$PYTHON" -c "import json,sys; print(json.dumps(json.load(sys.stdin)['metrics'], indent=2))"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi

TRAIN_DATA="${TRAIN_DATA:-data/processed/continuation_train_v6_candidate.jsonl}"
VALIDATION_DATA="${VALIDATION_DATA:-data/processed/continuation_validation_v6_candidate.jsonl}"

while [ ! -f data/processed/finish_v5s.log ]; do
  sleep 120
done

if [ ! -f models/chan1-v5s-lora-parent/adapter_model.safetensors ]; then
  echo 'v5s adapter missing; not starting v6s' > data/processed/auto_v6s.log
  exit 1
fi

# Prefer hard+holdout evidence when the post-v5s watcher provides it. If the watcher
# is unavailable, fall back to the extended benchmark instead of blocking forever.
waited=0
while pgrep -f post_v5s_bench_watch.sh >/dev/null 2>&1 && [ "$waited" -lt 7200 ]; do
  sleep 120
  waited=$((waited + 120))
done

CHOICE_FILE=data/processed/v6s_adapter_choice.json
"$PYTHON" - <<'PY'
import json
from pathlib import Path

def load(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None

def score(model, tag):
    total = 0
    available = 0
    paths = [Path(f"data/processed/benchmark_summary_{model}.json")]
    paths += [Path(f"data/processed/benchmark_summary_{tag}_{suite}.json") for suite in ("hard", "holdout")]
    for path in paths:
        data = load(path)
        if data and "passed" in data:
            total += int(data["passed"])
            available += 1
    return total, available

v4_total, v4_suites = score("chan1-v4s", "v4s")
v5_total, v5_suites = score("chan1-v5s", "v5s")
# Compare only when both sides have the same amount of suite evidence. Otherwise use extended only.
if v4_suites != v5_suites:
    v4_total = (load("data/processed/benchmark_summary_chan1-v4s.json") or {}).get("passed", 0)
    v5_total = (load("data/processed/benchmark_summary_chan1-v5s.json") or {}).get("passed", 0)
winner = "v5s" if v5_total >= v4_total else "v4s"
adapter = "models/chan1-v5s-lora-parent" if winner == "v5s" else "models/chan1-v4s-lora-parent"
out = {
    "winner": winner,
    "adapter": adapter,
    "v4s_score": v4_total,
    "v5s_score": v5_total,
    "v4s_suites": v4_suites,
    "v5s_suites": v5_suites,
}
Path("data/processed/v6s_adapter_choice.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out))
PY

ADAPTER="$("$PYTHON" - <<'PY'
import json
print(json.load(open('data/processed/v6s_adapter_choice.json'))['adapter'])
PY
)"

if [ ! -f "$TRAIN_DATA" ]; then
  echo "v6 continuation data missing at $TRAIN_DATA; not starting v6s" >> data/processed/auto_v6s.log
  exit 1
fi

{
  echo "choice:"
  cat "$CHOICE_FILE"
  echo "starting v6s from $ADAPTER at $(date -u +%FT%TZ)"
} > data/processed/auto_v6s.log

"$PYTHON" -m chanforge.train_qlora \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --train "$TRAIN_DATA" \
  --validation "$VALIDATION_DATA" \
  --adapter "$ADAPTER" \
  --max-seq-len 1280 \
  --batch-size 1 \
  --grad-accum 16 \
  --learning-rate 5e-5 \
  --epochs 1 \
  --out models/chan1-v6s-lora-parent \
  > data/processed/continuation_v6s_train_parent.log 2>&1

if [ ! -f models/chan1-v6s-lora-parent/adapter_model.safetensors ]; then
  echo 'v6s training ended without final adapter' >> data/processed/auto_v6s.log
  exit 1
fi

BENCH_COMPARE=data/processed/benchmark_results_chan1-v5s.jsonl \
  scripts/finish_iteration.sh chan1-v6s models/chan1-v6s-lora-parent \
  > data/processed/finish_v6s.log 2>&1

{
for SUITE in hard holdout holdout2; do
  PROMPTS="configs/benchmark_prompts_${SUITE}.jsonl"
  "$PYTHON" -m chanforge.eval_ollama \
    --model chan1-v6s \
    --prompts "$PROMPTS" \
    --out "data/processed/benchmark_results_v6s_${SUITE}.jsonl" \
    --summary-out "data/processed/benchmark_summary_v6s_${SUITE}.json"
done
} > data/processed/post_v6s_benchmarks.log 2>&1

echo "v6s finished at $(date -u +%FT%TZ)" >> data/processed/auto_v6s.log

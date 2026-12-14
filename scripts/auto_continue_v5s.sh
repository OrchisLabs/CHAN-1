#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi
TRAIN_PID="${1:?usage: scripts/auto_continue_v5s.sh <v4s-train-pid>}"

while kill -0 "$TRAIN_PID" 2>/dev/null; do
  sleep 60
done

if [ ! -f models/chan1-v4s-lora-parent/adapter_model.safetensors ]; then
  echo 'v4s training ended without final adapter' > data/processed/finish_v4s.log
  exit 1
fi

scripts/finish_iteration.sh chan1-v4s models/chan1-v4s-lora-parent > data/processed/finish_v4s.log 2>&1
if [ -x deps/ollama/bin/ollama ]; then
  deps/ollama/bin/ollama stop chan1-v4s >/dev/null 2>&1 || true
fi

TRAIN_DATA=data/processed/continuation_train_v5b.jsonl
VALIDATION_DATA=data/processed/continuation_validation_v5b.jsonl
if [ ! -f "$TRAIN_DATA" ]; then
  TRAIN_DATA=data/processed/continuation_train_v5a.jsonl
  VALIDATION_DATA=data/processed/continuation_validation_v5a.jsonl
fi
if [ ! -f "$TRAIN_DATA" ]; then
  echo 'v5 continuation data missing; not starting v5s' >> data/processed/finish_v4s.log
  exit 0
fi

"$PYTHON" -m chanforge.train_qlora \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --train "$TRAIN_DATA" \
  --validation "$VALIDATION_DATA" \
  --adapter models/chan1-v4s-lora-parent \
  --max-seq-len 1280 \
  --batch-size 1 \
  --grad-accum 16 \
  --learning-rate 6e-5 \
  --epochs 1 \
  --out models/chan1-v5s-lora-parent \
  > data/processed/continuation_v5s_train_parent.log 2>&1

if [ -f models/chan1-v5s-lora-parent/adapter_model.safetensors ]; then
  scripts/finish_iteration.sh chan1-v5s models/chan1-v5s-lora-parent > data/processed/finish_v5s.log 2>&1
else
  echo 'v5s training ended without final adapter' > data/processed/finish_v5s.log
fi

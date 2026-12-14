#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi
fi

"$PYTHON" -m chanforge.train_qlora \
  --model "${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}" \
  --train "${TRAIN:-data/processed/continuation_train.jsonl}" \
  --validation "${VALIDATION:-data/processed/continuation_validation.jsonl}" \
  --adapter "${ADAPTER:-models/qwen-chan-lora}" \
  --max-seq-len "${MAX_SEQ_LEN:-1024}" \
  --batch-size "${BATCH_SIZE:-2}" \
  --grad-accum "${GRAD_ACCUM:-8}" \
  --learning-rate "${LEARNING_RATE:-8e-5}" \
  --epochs "${EPOCHS:-1}" \
  --out "${OUT:-models/chan1-v2-lora}"

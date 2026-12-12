#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m chanforge.train_qlora \
  --model "${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}" \
  --max-seq-len "${MAX_SEQ_LEN:-1024}" \
  --batch-size "${BATCH_SIZE:-2}" \
  --grad-accum "${GRAD_ACCUM:-8}" \
  --lora-r 16 \
  --lora-alpha 32 \
  --epochs "${EPOCHS:-2}" \
  --out "${OUT:-models/qwen-chan-lora}"

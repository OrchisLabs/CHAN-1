#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m chanforge.train_qlora \
  --model "${BASE_MODEL:-Qwen/Qwen3-8B}" \
  --max-seq-len "${MAX_SEQ_LEN:-1024}" \
  --batch-size 1 \
  --grad-accum 16 \
  --lora-r 16 \
  --lora-alpha 32 \
  --epochs "${EPOCHS:-1}" \
  --out "${OUT:-models/qwen-chan-lora}"

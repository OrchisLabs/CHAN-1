#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MERGED="${MERGED:-models/qwen-chan-merged}"
OUT="${OUT:-models/qwen-chan-mlx-4bit}"
Q_BITS="${Q_BITS:-4}"
if [ ! -x deps/mlx-venv/bin/python ]; then
  python3 -m venv deps/mlx-venv
fi
PYTHON=deps/mlx-venv/bin/python
"$PYTHON" -m pip install -q -U pip
if [ "${MLX_CUDA:-1}" = "1" ]; then
  "$PYTHON" -m pip install -q 'mlx[cuda12]' mlx-lm
else
  "$PYTHON" -m pip install -q mlx mlx-lm
fi
rm -rf "$OUT"
"$PYTHON" -m mlx_lm convert --hf-path "$MERGED" --mlx-path "$OUT" -q --q-bits "$Q_BITS"
echo "wrote $OUT"

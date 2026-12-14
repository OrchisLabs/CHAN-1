#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ADAPTER="${1:?usage: scripts/package_adapter.sh <adapter-dir> [out.tgz]}"
NAME="$(basename "$ADAPTER")"
OUT="${2:-models/${NAME}.tar.gz}"
tar --exclude='checkpoint-*' -czf "$OUT" -C "$(dirname "$ADAPTER")" "$NAME"
ls -lh "$OUT"

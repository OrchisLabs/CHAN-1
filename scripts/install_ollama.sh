#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p deps/ollama
if [ ! -x deps/ollama/bin/ollama ]; then
  curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | tar --use-compress-program=unzstd -x -C deps/ollama
fi
deps/ollama/bin/ollama --version

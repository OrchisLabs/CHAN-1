#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m chanforge.scrape_4chan --boards vg --max-threads-per-board 2 --out data/raw/4chan.jsonl
python3 -m chanforge.scrape_mediawiki --api https://soysylum.org/api.php --max-pages 10 --out data/raw/mediawiki.jsonl
python3 -m chanforge.ingest_soyjakwiki_hf --max-pages 25 --out data/raw/soyjakwiki.jsonl
python3 -m chanforge.mine_github --seed-repo psf/requests --query 'language:Python stars:>50000' --max-repos-per-query 1 --max-files-per-repo 8 --out data/raw/github_code.jsonl
python3 -m chanforge.rag_index
python3 -m chanforge.build_dataset --max-thread-examples 100 --max-wiki-examples 100 --max-code-examples 100

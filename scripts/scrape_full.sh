#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi
fi

# Live catalog only by default. Add --include-archive yourself if you really want days of API crawling.
"$PYTHON" -m chanforge.scrape_4chan \
  --max-threads-per-board "${FOURCHAN_THREADS_PER_BOARD:-20}" \
  --out data/raw/4chan.jsonl

"$PYTHON" -m chanforge.scrape_mediawiki \
  --api https://soysylum.org/api.php \
  --max-pages 0 \
  --out data/raw/mediawiki.jsonl

"$PYTHON" -m chanforge.ingest_soyjakwiki_hf --out data/raw/soyjakwiki.jsonl

"$PYTHON" -m chanforge.mine_github \
  --max-repos-per-query "${GITHUB_REPOS_PER_QUERY:-5}" \
  --max-files-per-repo "${GITHUB_FILES_PER_REPO:-80}" \
  --out data/raw/github_code.jsonl

"$PYTHON" -m chanforge.mine_github \
  --no-search \
  --seed-repo FunkinCrew/Funkin \
  --seed-repo rustdesk/rustdesk \
  --seed-repo louislam/uptime-kuma \
  --seed-repo iina/iina \
  --max-files-per-repo "${GITHUB_FILES_PER_REPO:-80}" \
  --out data/raw/github_code_extra.jsonl

"$PYTHON" -m chanforge.mine_github \
  --query 'topic:pebble stars:<50' \
  --query 'pebble watchface language:C stars:<50' \
  --query 'pebble watchapp language:C stars:<50' \
  --query 'pebble language:JavaScript stars:<50' \
  --max-repos-per-query "${PEBBLE_REPOS_PER_QUERY:-25}" \
  --max-files-per-repo "${PEBBLE_FILES_PER_REPO:-35}" \
  --max-file-chars 16000 \
  --max-archive-mb 25 \
  --mode zip \
  --out data/raw/github_code_pebble.jsonl

"$PYTHON" -m chanforge.mine_github \
  --no-search \
  --seed-repo coredevices/PebbleOS \
  --seed-repo google/pebble \
  --seed-repo pebble-dev/RebbleOS \
  --max-files-per-repo "${PEBBLE_OS_FILES_PER_REPO:-140}" \
  --max-file-chars 16000 \
  --mode selective \
  --out data/raw/pebble_os_code.jsonl

"$PYTHON" -m chanforge.mine_github \
  --query 'topic:pebble' \
  --query 'topic:pebble-watchface' \
  --query 'pebble watchface language:C' \
  --query 'pebble app language:C' \
  --query 'pebble timeline language:JavaScript' \
  --query 'pebble-sdk' \
  --max-repos-per-query "${PEBBLE_ALL_REPOS_PER_QUERY:-40}" \
  --max-files-per-repo "${PEBBLE_ALL_FILES_PER_REPO:-25}" \
  --max-file-chars 16000 \
  --max-archive-mb 25 \
  --mode zip \
  --delay 8 \
  --out data/raw/github_code_pebble_all.jsonl

"$PYTHON" -m chanforge.scrape_rebble_store \
  --min-hearts "${PEBBLE_STORE_MIN_HEARTS:-50}" \
  --catalog-out data/raw/pebble_store_catalog.jsonl \
  --code-out data/raw/pebble_store_code.jsonl \
  --max-files-per-repo "${PEBBLE_STORE_FILES_PER_REPO:-25}" \
  --max-file-chars 14000

"$PYTHON" -m chanforge.scrape_knowyourmeme \
  --max-pages "${KYM_PAGES:-800}" \
  --delay "${KYM_DELAY:-0.5}" \
  --out data/raw/knowyourmeme.jsonl

"$PYTHON" -m chanforge.scrape_knowyourmeme \
  --max-pages "${KYM_VIEW_PAGES:-800}" \
  --delay "${KYM_DELAY:-0.5}" \
  --sort views \
  --out data/raw/knowyourmeme_views.jsonl

"$PYTHON" -m chanforge.mine_github \
  --no-search \
  --seed-user HenryTheAddict \
  --seed-user nubbybubby \
  --max-files-per-repo "${USER_FILES_PER_REPO:-30}" \
  --max-file-chars 16000 \
  --max-archive-mb 30 \
  --mode zip \
  --out data/raw/github_code_users.jsonl

"$PYTHON" -m chanforge.mine_github \
  --no-search \
  --seed-repo processing/p5.js-web-editor \
  --seed-repo TriliumNext/Trilium \
  --seed-repo coder/code-server \
  --seed-repo outline/outline \
  --seed-repo element-hq/element-web \
  --seed-repo bitwarden/clients \
  --seed-repo laurent22/joplin \
  --seed-repo jitsi/jitsi-meet \
  --seed-repo atom/atom \
  --seed-repo mempool/mempool \
  --max-files-per-repo "${WEB_FILES_PER_REPO:-55}" \
  --max-file-chars 16000 \
  --mode selective \
  --out data/raw/github_code_web.jsonl

if [ -d /home/ubuntu/repos/MusicOS ]; then
  "$PYTHON" -m chanforge.scan_local_code /home/ubuntu/repos/MusicOS \
    --repo-name HenryTheAddict/MusicOS \
    --max-files 200 \
    --out data/raw/local_musicos_code.jsonl
fi

"$PYTHON" -m chanforge.ingest_aiaf_4chan \
  --rows-per-board "${AIAF_ROWS_PER_BOARD:-1000}" \
  --scan-limit-per-board "${AIAF_SCAN_LIMIT_PER_BOARD:-5000}" \
  --out data/raw/4chan_archive_sft.jsonl

"$PYTHON" -m chanforge.ingest_hf_sft \
  --dataset teknium/OpenHermes-2.5 \
  --schema openhermes \
  --max-rows "${OPENHERMES_ROWS:-8000}" \
  --out data/raw/openhermes_sft.jsonl

"$PYTHON" -m chanforge.ingest_hf_sft \
  --dataset glaiveai/glaive-function-calling-v2 \
  --schema glaive \
  --max-rows "${GLAIVE_ROWS:-5000}" \
  --out data/raw/glaive_sft.jsonl

"$PYTHON" -m chanforge.rag_index
"$PYTHON" -m chanforge.build_dataset \
  --max-thread-examples "${THREAD_EXAMPLES:-20000}" \
  --max-per-thread "${MAX_PER_THREAD:-10}" \
  --max-wiki-examples "${WIKI_EXAMPLES:-2500}" \
  --max-code-examples "${CODE_EXAMPLES:-30000}" \
  --extra-sft data/raw/4chan_archive_sft.jsonl \
  --extra-sft data/raw/openhermes_sft.jsonl \
  --extra-sft data/raw/glaive_sft.jsonl
"$PYTHON" -m chanforge.validate_dataset data/processed/sft_train.jsonl data/processed/sft_validation.jsonl | tee data/processed/dataset_validation.json

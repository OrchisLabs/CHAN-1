from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from .common import USER_AGENT, jsonl_write
from .ingest_hf_sft import convert_openhermes, weak_exact_echo

BASE = "https://huggingface.co/datasets/AiAF/4chan-boards-sft-datasets/resolve/main/datasets"
BOARDS = [
    "a", "b", "bant", "biz", "ck", "co", "diy", "fit", "g", "his", "int", "jp",
    "k", "lit", "m", "mu", "out", "r9k", "sci", "trash", "v", "vg", "vmg", "vt",
]


def stream_board(board: str, max_rows: int, max_row_chars: int, scan_limit: int, skip_rows: int, skip_fingerprints: set[str] | None = None) -> list[dict]:
    url = f"{BASE}/{board}-sft-multiturn.jsonl"
    rows = []
    seen = set()
    prior = skip_fingerprints or set()
    scanned = 0
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        while len(rows) < max_rows and scanned < scan_limit + skip_rows:
            line = response.readline()
            if not line:
                break
            scanned += 1
            if scanned <= skip_rows:
                continue
            if len(line) > max_row_chars * 2:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            converted = convert_openhermes(raw)
            if not converted or weak_exact_echo(converted["messages"]):
                continue
            total_chars = sum(len(turn.get("content") or "") for turn in converted["messages"])
            if total_chars > max_row_chars:
                continue
            fingerprint = "\x1f".join(turn.get("content") or "" for turn in converted["messages"])
            if fingerprint in seen or fingerprint in prior:
                continue
            seen.add(fingerprint)
            converted["source"] = "4chan_archive_sft"
            converted["metadata"] = {"source_dataset": "AiAF/4chan-boards-sft-datasets", "board": board}
            rows.append(converted)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream bounded samples from the public AiAF 4chan board SFT dataset without downloading multi-GB shards.")
    parser.add_argument("--boards", nargs="*", default=BOARDS)
    parser.add_argument("--rows-per-board", type=int, default=300)
    parser.add_argument("--scan-limit-per-board", type=int, default=3000)
    parser.add_argument("--skip-per-board", type=int, default=500, help="Skip early rows dominated by the first thread in each board shard.")
    parser.add_argument("--max-row-chars", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default="data/raw/4chan_archive_sft.jsonl")
    parser.add_argument("--existing", help="Existing archive JSONL whose exact message fingerprints should be skipped.")
    args = parser.parse_args()

    skip_fingerprints = set()
    if args.existing:
        try:
            with open(args.existing, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    skip_fingerprints.add("\x1f".join(turn.get("content") or "" for turn in row.get("messages", [])))
        except FileNotFoundError:
            pass

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(stream_board, board, args.rows_per_board, args.max_row_chars, args.scan_limit_per_board, args.skip_per_board, skip_fingerprints): board
            for board in args.boards
        }
        for future in as_completed(futures):
            board = futures[future]
            try:
                board_rows = future.result()
                rows.extend(board_rows)
                print(f"{board}: {len(board_rows)} examples", flush=True)
            except Exception as exc:
                print(f"{board}: failed: {exc}", flush=True)
    count = jsonl_write(args.out, rows)
    print(f"wrote {count} examples to {args.out}")


if __name__ == "__main__":
    main()

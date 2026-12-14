from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .common import jsonl_read, jsonl_write


def focus_repos(paths: list[str]) -> set[str]:
    repos = set()
    for path in paths:
        if not Path(path).exists():
            continue
        for row in jsonl_read(path):
            if row.get("repo"):
                repos.add(row["repo"])
    return repos


def sample(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    rows = list(rows)
    rng.shuffle(rows)
    return rows[:count]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a smaller continuation-training mixture from a full SFT dataset.")
    parser.add_argument("--train", default="data/processed/sft_train_v4.jsonl")
    parser.add_argument("--validation", default="data/processed/sft_validation_v4.jsonl")
    parser.add_argument("--out", default="data/processed/continuation_train.jsonl")
    parser.add_argument("--validation-out", default="data/processed/continuation_validation.jsonl")
    parser.add_argument("--validation-max", type=int, default=500)
    parser.add_argument("--focus-code", type=int, default=2500)
    parser.add_argument("--wiki", type=int, default=800)
    parser.add_argument("--memes", type=int, default=1000)
    parser.add_argument("--other-code", type=int, default=200)
    parser.add_argument("--archive", type=int, default=2500)
    parser.add_argument("--thread", type=int, default=1500)
    parser.add_argument("--openhermes", type=int, default=250)
    parser.add_argument("--glaive", type=int, default=350)
    parser.add_argument("--tool-negatives", type=int, default=200)
    parser.add_argument("--code-tool-negatives", type=int, default=300)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    rows = list(jsonl_read(args.train))
    repos = focus_repos([
        "data/raw/github_code_pebble.jsonl",
        "data/raw/pebble_os_code.jsonl",
        "data/raw/github_code_web.jsonl",
        "data/raw/github_code_web_extra.jsonl",
        "data/raw/github_code_nubbybubby.jsonl",
        "data/raw/github_code_henry.jsonl",
        "data/raw/github_code_henry_large.jsonl",
        "data/raw/github_code_henry_selective.jsonl",
        "data/raw/github_code_henry_missing.jsonl",
        "data/raw/github_code_users.jsonl",
        "data/raw/github_code_pebble_all.jsonl",
        "data/raw/github_code_pebble_all_xl.jsonl",
        "data/raw/pebble_store_code.jsonl",
        "data/raw/github_code_rhythm.jsonl",
        "data/raw/github_code_rhythm_extra.jsonl",
    ])

    def is_code(row: dict) -> bool:
        source = row.get("source") or ""
        return source.startswith("github_code") and source != "github_code_tool_negative"

    priority_repos = focus_repos(["data/raw/github_code_nubbybubby.jsonl"])

    selected = []
    selected.extend(row for row in rows if (row.get("source") or "").startswith("synthetic_"))
    selected.extend(row for row in rows if is_code(row) and (row.get("metadata") or {}).get("repo") in priority_repos)
    selected.extend(sample([row for row in rows if row.get("source") == "mediawiki"], args.wiki, rng))
    selected.extend(sample([row for row in rows if row.get("source") == "knowyourmeme"], args.memes, rng))
    selected.extend(sample([row for row in rows if is_code(row) and (row.get("metadata") or {}).get("repo") in repos and (row.get("metadata") or {}).get("repo") not in priority_repos], args.focus_code, rng))
    selected.extend(sample([row for row in rows if is_code(row) and (row.get("metadata") or {}).get("repo") not in repos], args.other_code, rng))
    selected.extend(sample([row for row in rows if row.get("source") == "4chan_archive_sft"], args.archive, rng))
    selected.extend(sample([row for row in rows if row.get("source") == "4chan_thread"], args.thread, rng))
    selected.extend(sample([row for row in rows if row.get("source") == "openhermes"], args.openhermes, rng))
    selected.extend(sample([row for row in rows if row.get("source") == "glaive_function_calling"], args.glaive, rng))
    selected.extend(sample([row for row in rows if row.get("source") == "openhermes_tool_negative"], args.tool_negatives, rng))
    selected.extend(sample([row for row in rows if row.get("source") == "github_code_tool_negative"], args.code_tool_negatives, rng))

    rng.shuffle(selected)
    train_count = jsonl_write(args.out, selected)
    validation_rows = list(jsonl_read(args.validation))
    if len(validation_rows) > args.validation_max:
        validation_rows = sample(validation_rows, args.validation_max, rng)
    validation_count = jsonl_write(args.validation_out, validation_rows)
    stats = {
        "train": train_count,
        "validation": validation_count,
        "focus_repos": len(repos),
        "sources": dict(Counter(row.get("source") for row in selected)),
    }
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

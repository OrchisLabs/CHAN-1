from __future__ import annotations

import argparse
from collections import defaultdict

from .common import jsonl_read


def load(path: str) -> dict[str, dict]:
    return {row["name"]: row for row in jsonl_read(path)}


def category_stats(rows: list[dict]) -> dict[str, tuple[int, int]]:
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        category = row.get("category", "uncategorized")
        stats[category][0] += int(bool(row.get("ok")))
        stats[category][1] += 1
    return {key: (passed, total) for key, (passed, total) in stats.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two benchmark_results JSONL files by prompt name.")
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()
    before = load(args.before)
    after = load(args.after)
    common = sorted(set(before) & set(after))
    before_rows = [before[name] for name in common]
    after_rows = [after[name] for name in common]
    print(f"overall: {sum(bool(r.get('ok')) for r in before_rows)}/{len(common)} -> {sum(bool(r.get('ok')) for r in after_rows)}/{len(common)}")
    before_stats = category_stats(before_rows)
    after_stats = category_stats(after_rows)
    for category in sorted(set(before_stats) | set(after_stats)):
        b = before_stats.get(category, (0, 0))
        a = after_stats.get(category, (0, 0))
        print(f"{category}: {b[0]}/{b[1]} -> {a[0]}/{a[1]}")
    improved = [name for name in common if not before[name].get("ok") and after[name].get("ok")]
    regressed = [name for name in common if before[name].get("ok") and not after[name].get("ok")]
    print("improved:", ", ".join(improved) or "none")
    print("regressed:", ", ".join(regressed) or "none")


if __name__ == "__main__":
    main()

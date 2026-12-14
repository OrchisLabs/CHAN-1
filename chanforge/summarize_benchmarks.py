from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize benchmark summary JSON files as a compact markdown table.")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    rows = []
    for raw in args.paths:
        for path in sorted(Path().glob(raw)) if any(ch in raw for ch in "*?[") else [Path(raw)]:
            try:
                data = json.loads(path.read_text())
            except Exception:
                continue
            rows.append((path.name, data))
    suites = sorted({suite for _, data in rows for suite in data.get("categories", {})})
    print("| file | model | passed | " + " | ".join(suites) + " |")
    print("|---|---|---:|" + "---:|" * len(suites))
    for name, data in rows:
        categories = data.get("categories", {})
        cells = [f"{stats.get('passed', 0)}/{stats.get('total', 0)}" for stats in (categories.get(suite, {}) for suite in suites)]
        print(f"| {name} | {data.get('model', '?')} | {data.get('passed', 0)}/{data.get('total', 0)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

from .common import clamp_text, jsonl_write, stable_id
from .mine_github import CODE_EXTENSIONS, SKIP_DIRS, SKIP_FILES


def scan_local(root: str | Path, max_files: int, max_file_chars: int, repo_name: str | None = None) -> list[dict]:
    root = Path(root).resolve()
    rows = []
    for path in sorted(root.rglob("*")):
        if len(rows) >= max_files:
            break
        if not path.is_file() or path.suffix.lower() not in CODE_EXTENSIONS or path.name in SKIP_FILES:
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS or part.startswith(".") for part in rel.parts[:-1]):
            continue
        try:
            if path.stat().st_size > max_file_chars * 4:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        rows.append(
            {
                "id": stable_id("local", root, rel),
                "source": "local_code",
                "repo": repo_name or root.name,
                "repo_url": str(root),
                "license": "unknown-local",
                "path": str(rel),
                "language": path.suffix.lower().lstrip("."),
                "text": clamp_text(text, max_file_chars),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan a local source tree into the same JSONL format as mined GitHub code.")
    parser.add_argument("root")
    parser.add_argument("--repo-name")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-files", type=int, default=100)
    parser.add_argument("--max-file-chars", type=int, default=20000)
    args = parser.parse_args()
    count = jsonl_write(args.out, scan_local(args.root, args.max_files, args.max_file_chars, args.repo_name))
    print(f"wrote {count} files to {args.out}")


if __name__ == "__main__":
    main()

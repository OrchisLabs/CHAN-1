from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from .common import clamp_text, jsonl_read

SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS pages USING fts5(title, text, source, tokenize='porter unicode61');
"""


def build_index(paths: list[str], db_path: str, chunk_chars: int = 2400) -> int:
    db = sqlite3.connect(db_path)
    db.execute("DROP TABLE IF EXISTS pages")
    db.executescript(SCHEMA)
    count = 0
    for path in paths:
        if not Path(path).exists():
            continue
        for row in jsonl_read(path):
            text = (row.get("text") or "").strip()
            title = row.get("title") or "untitled"
            if len(text) < 100 or row.get("is_redirect"):
                continue
            for index in range(0, min(len(text), chunk_chars * 4), chunk_chars):
                chunk = text[index : index + chunk_chars]
                db.execute("INSERT INTO pages(title, text, source) VALUES (?, ?, ?)", (title, chunk, row.get("source") or "wiki"))
                count += 1
    db.commit()
    db.close()
    return count


def search(db_path: str, query: str, limit: int = 4) -> list[dict]:
    import re

    terms = re.findall(r"[\w']+", query.lower())[:10]
    if not terms:
        return []
    fts_query = " OR ".join('"' + term.replace('"', ' ') + '"' for term in terms)
    db = sqlite3.connect(db_path)
    try:
        rows = db.execute(
            "SELECT title, snippet(pages, 1, '[', ']', ' … ', 12), text, bm25(pages) AS rank FROM pages WHERE pages MATCH ? ORDER BY rank LIMIT ?",
            (fts_query, limit),
        ).fetchall()
    except sqlite3.Error:
        rows = []
    db.close()
    return [{"title": title, "snippet": snippet, "text": text, "rank": rank} for title, snippet, text, rank in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a local sqlite FTS retrieval index over wiki JSONL files.")
    parser.add_argument("paths", nargs="*", default=["data/raw/mediawiki.jsonl", "data/raw/soyjakwiki.jsonl"])
    parser.add_argument("--db", default="data/processed/wiki_rag.sqlite")
    args = parser.parse_args()
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    count = build_index(args.paths, args.db)
    print(f"indexed {count} chunks in {args.db}")


if __name__ == "__main__":
    main()

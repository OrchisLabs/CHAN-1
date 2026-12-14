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


QUESTION_STOPWORDS = {
    "a", "about", "an", "and", "are", "be", "can", "does", "do", "give", "i", "im", "in", "is", "it", "lazy", "like", "me", "mean", "meme", "memes", "of", "on", "please", "quick", "rundown", "say", "tell", "the", "to", "was", "what", "whats", "who", "wiki", "with", "you",
}


def search(db_path: str, query: str, limit: int = 4) -> list[dict]:
    import re

    raw_terms = re.findall(r"[\w']+", query.lower())[:16]
    terms = [term for term in raw_terms if term not in QUESTION_STOPWORDS and len(term) > 1] or raw_terms[:4]
    if not terms:
        return []
    fts_query = " OR ".join('"' + term.replace('"', ' ') + '"' for term in terms)
    db = sqlite3.connect(db_path)

    def normalized(value: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value.lower())).strip()

    wanted = " ".join(terms)
    wanted_norm = normalized(wanted)
    try:
        size_rows = db.execute("SELECT title, SUM(LENGTH(text)) FROM pages GROUP BY title").fetchall()
        titles = [row[0] for row in size_rows]
        title_sizes = {title: size or 0 for title, size in size_rows}
    except sqlite3.Error:
        titles = []
        title_sizes = {}

    def title_score(title: str) -> tuple:
        title_norm = normalized(title)
        overlap = sum(term in title_norm for term in terms)
        exact = int(bool(wanted_norm) and title_norm == wanted_norm)
        contained = int(bool(wanted_norm) and len(wanted_norm) > 3 and wanted_norm in title_norm)
        exact_casefold = int(title.lower() == wanted.lower())
        exact_surface = int(title in query)
        size_preference = -title_sizes.get(title, 0) if exact else len(title_norm)
        return (-exact, -contained, -exact_surface, -exact_casefold, -overlap, size_preference, len(title_norm), title_norm)

    ranked_titles = sorted((title for title in titles if sum(term in normalized(title) for term in terms) or normalized(title) == wanted_norm), key=title_score)
    direct_rows = []
    if ranked_titles and wanted_norm:
        best = ranked_titles[0]
        best_exact, best_contained, _, _, best_overlap, _, _, _ = title_score(best)
        if best_exact or best_contained or best_overlap <= -max(1, min(len(terms), 2)):
            try:
                direct_rows = db.execute(
                    "SELECT title, snippet(pages, 1, '[', ']', ' … ', 12), text, bm25(pages) AS rank FROM pages WHERE title = ? LIMIT 1",
                    (best,),
                ).fetchall()
            except sqlite3.Error:
                direct_rows = []
    if direct_rows:
        db.close()
        return [{"title": title, "snippet": snippet, "text": text, "rank": rank} for title, snippet, text, rank in direct_rows]

    try:
        rows = db.execute(
            "SELECT title, snippet(pages, 1, '[', ']', ' … ', 12), text, bm25(pages) AS rank FROM pages WHERE pages MATCH ? ORDER BY rank LIMIT ?",
            (fts_query, max(limit * 10, 30)),
        ).fetchall()
    except sqlite3.Error:
        rows = []
    db.close()

    def rerank(row: tuple) -> tuple:
        title, _, text, rank = row
        title_norm = normalized(title)
        text_lower = text.lower()
        title_hits = sum(term in title_norm for term in terms)
        body_hits = sum(term in text_lower for term in terms)
        exact_title = title_norm == wanted_norm or title_norm in normalized(query) or wanted_norm in title_norm
        return (-int(exact_title), -title_hits, -body_hits, rank)

    rows.sort(key=rerank)
    deduped = []
    seen_titles = set()
    for row in rows:
        if row[0] in seen_titles:
            continue
        seen_titles.add(row[0])
        deduped.append(row)
        if len(deduped) >= limit:
            break
    return [{"title": title, "snippet": snippet, "text": text, "rank": rank} for title, snippet, text, rank in deduped]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a local sqlite FTS retrieval index over wiki JSONL files.")
    parser.add_argument("paths", nargs="*", default=["data/raw/mediawiki.jsonl", "data/raw/soyjakwiki.jsonl", "data/raw/knowyourmeme.jsonl", "data/raw/knowyourmeme_views.jsonl"])
    parser.add_argument("--db", default="data/processed/wiki_rag.sqlite")
    args = parser.parse_args()
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    count = build_index(args.paths, args.db)
    print(f"indexed {count} chunks in {args.db}")


if __name__ == "__main__":
    main()

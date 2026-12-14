from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from .build_dataset import severe_abuse
from .common import clamp_text, jsonl_read

SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS pages USING fts5(title, text, source, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS redirects(alias TEXT, alias_norm TEXT, target TEXT, source TEXT);
"""


def norm_title(value: str) -> str:
    import re

    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value.lower())).strip()


def redirect_target(row: dict) -> str:
    import re

    target = (row.get("redirect_target") or "").strip()
    if target:
        return target
    match = re.match(r"REDIRECT\s+(?:\[\[)?([^\]\n]+?)(?:\]\])?\s*$", (row.get("text") or "").strip(), re.I)
    return match.group(1).strip() if match else ""


def build_index(paths: list[str], db_path: str, chunk_chars: int = 2400) -> int:
    db = sqlite3.connect(db_path)
    db.execute("DROP TABLE IF EXISTS pages")
    db.execute("DROP TABLE IF EXISTS redirects")
    db.executescript(SCHEMA)
    count = 0
    seen_chunks = set()
    for path in paths:
        if not Path(path).exists():
            continue
        rows = list(jsonl_read(path))
        content_titles = {((row.get("title") or "").lower(), row.get("source") or "wiki") for row in rows if not row.get("is_redirect")}
        for row in rows:
            text = (row.get("text") or "").strip()
            title = row.get("title") or "untitled"
            source = row.get("source") or "wiki"
            if row.get("is_redirect"):
                target = redirect_target(row)
                if target and (target.lower(), source) in content_titles:
                    db.execute("INSERT INTO redirects(alias, alias_norm, target, source) VALUES (?, ?, ?, ?)", (title, norm_title(title), target, source))
                continue
            if len(text) < 100:
                continue
            for index in range(0, min(len(text), chunk_chars * 4), chunk_chars):
                chunk = text[index : index + chunk_chars]
                if len(chunk) < 100 or severe_abuse(chunk):
                    continue
                chunk_key = (source, " ".join(chunk.split()).lower())
                if chunk_key in seen_chunks:
                    continue
                seen_chunks.add(chunk_key)
                db.execute("INSERT INTO pages(title, text, source) VALUES (?, ?, ?)", (title, chunk, source))
                count += 1
    db.commit()
    db.close()
    return count


QUESTION_STOPWORDS = {
    "a", "about", "an", "and", "are", "be", "can", "does", "do", "explain", "give", "i", "im", "imageboard", "in", "is", "it", "lazy", "like", "me", "mean", "meme", "memes", "of", "on", "please", "quick", "rundown", "say", "slang", "tell", "the", "to", "was", "what", "whats", "who", "wiki", "with", "you",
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
        size_rows = db.execute("SELECT title, source, SUM(LENGTH(text)) FROM pages GROUP BY title, source").fetchall()
        entries = [{"title": title, "source": source, "size": size or 0} for title, source, size in size_rows]
    except sqlite3.Error:
        entries = []

    prefer_wiki = "wiki" in query.lower() or "soyjak" in query.lower()

    if wanted_norm:
        has_exact_content = any(normalized(entry["title"]) == wanted_norm for entry in entries)
        redirect = None
        if not has_exact_content:
            try:
                redirect = db.execute("SELECT target, source FROM redirects WHERE alias_norm = ? ORDER BY LENGTH(alias) ASC, LOWER(alias) != LOWER(?) ASC, alias ASC LIMIT 1", (wanted_norm, wanted_norm)).fetchone()
            except sqlite3.Error:
                redirect = None
        if redirect:
            target, source = redirect
            rows = db.execute(
                "SELECT title, snippet(pages, 1, '[', ']', ' … ', 12), text, bm25(pages) AS rank, source FROM pages WHERE LOWER(title) = LOWER(?) AND source = ? ORDER BY rowid ASC LIMIT 2",
                (target, source),
            ).fetchall()
            if rows:
                db.close()
                return [{"title": title, "snippet": snippet, "text": text, "rank": rank, "source": source} for title, snippet, text, rank, source in rows]

    def title_score(entry: dict) -> tuple:
        title = entry["title"]
        title_norm = normalized(title)
        overlap = sum(term in title_norm for term in terms)
        exact = int(bool(wanted_norm) and title_norm == wanted_norm)
        contained = int(bool(wanted_norm) and len(wanted_norm) > 3 and wanted_norm in title_norm)
        exact_casefold = int(title.lower() == wanted.lower())
        exact_surface = int(title in query)
        size_preference = -entry["size"] if exact else len(title_norm)
        is_kym = entry["source"] == "knowyourmeme"
        source_preference = int(is_kym if prefer_wiki else not is_kym)
        return (-exact, -contained, -exact_surface, -exact_casefold, source_preference, -overlap, size_preference, len(title_norm), title_norm)

    ranked_entries = sorted((entry for entry in entries if sum(term in normalized(entry["title"]) for term in terms) or normalized(entry["title"]) == wanted_norm), key=title_score)
    direct_rows = []
    if ranked_entries and wanted_norm:
        best = ranked_entries[0]
        best_exact, best_contained, _, _, _, best_overlap, _, _, _ = title_score(best)
        if best_exact or best_contained or best_overlap <= -max(1, min(len(terms), 2)):
            try:
                direct_rows = db.execute(
                    "SELECT title, snippet(pages, 1, '[', ']', ' … ', 12), text, bm25(pages) AS rank, source FROM pages WHERE title = ? AND source = ? ORDER BY rowid ASC LIMIT 2",
                    (best["title"], best["source"]),
                ).fetchall()
            except sqlite3.Error:
                direct_rows = []
    if direct_rows:
        db.close()
        return [{"title": title, "snippet": snippet, "text": text, "rank": rank, "source": source} for title, snippet, text, rank, source in direct_rows]

    try:
        rows = db.execute(
            "SELECT title, snippet(pages, 1, '[', ']', ' … ', 12), text, bm25(pages) AS rank, source FROM pages WHERE pages MATCH ? ORDER BY rank LIMIT ?",
            (fts_query, max(limit * 10, 30)),
        ).fetchall()
    except sqlite3.Error:
        rows = []
    db.close()

    def rerank(row: tuple) -> tuple:
        title, _, text, rank, source = row
        title_norm = normalized(title)
        text_lower = text.lower()
        title_hits = sum(term in title_norm for term in terms)
        body_hits = sum(term in text_lower for term in terms)
        exact_title = title_norm == wanted_norm or title_norm in normalized(query) or wanted_norm in title_norm
        is_kym = source == "knowyourmeme"
        source_preference = int(is_kym if prefer_wiki else not is_kym)
        return (-int(exact_title), source_preference, -title_hits, -body_hits, rank)

    rows.sort(key=rerank)
    required_hits = 1 if len(terms) == 1 else 2

    def hit_count(row: tuple) -> int:
        title, _, text, _, _ = row
        title_norm = normalized(title)
        text_lower = text.lower()
        return sum(term in title_norm for term in terms) + sum(term in text_lower for term in terms)

    rows = [row for row in rows if hit_count(row) >= required_hits]
    deduped = []
    seen_titles = set()
    for row in rows:
        if row[0] in seen_titles:
            continue
        seen_titles.add(row[0])
        deduped.append(row)
        if len(deduped) >= limit:
            break
    return [{"title": title, "snippet": snippet, "text": text, "rank": rank, "source": source} for title, snippet, text, rank, source in deduped]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a local sqlite FTS retrieval index over wiki JSONL files.")
    parser.add_argument("paths", nargs="*", default=["data/raw/mediawiki.jsonl", "data/raw/soyjakwiki.jsonl", "data/raw/knowyourmeme.jsonl", "data/raw/knowyourmeme_views.jsonl", "data/raw/knowyourmeme_oldest.jsonl", "data/raw/knowyourmeme_classics.jsonl", "data/raw/knowyourmeme_comments.jsonl", "data/raw/knowyourmeme_targeted.jsonl", "data/raw/knowyourmeme_canonical.jsonl"])
    parser.add_argument("--db", default="data/processed/wiki_rag.sqlite")
    args = parser.parse_args()
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    count = build_index(args.paths, args.db)
    print(f"indexed {count} chunks in {args.db}")


if __name__ == "__main__":
    main()

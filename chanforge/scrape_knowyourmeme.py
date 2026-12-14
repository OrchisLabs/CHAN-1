from __future__ import annotations

import argparse
import re
import time
import urllib.request
from html import unescape
from pathlib import Path

from bs4 import BeautifulSoup

from .common import USER_AGENT, clamp_text, jsonl_write, stable_id

SITEMAP = "https://knowyourmeme.com/sitemap.xml"
SKIP_SECTIONS = {
    "search interest",
    "external references",
    "various examples",
    "recent images",
    "recent videos",
    "top comment",
    "editorial comments",
}


def fetch(url: str, timeout: int = 40) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT + " personal-research"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def meme_urls(limit: int, sort: str = "newest") -> list[str]:
    urls = []
    seen = set()
    page = 1
    while len(urls) < limit and page <= 200:
        suffix = "" if sort == "newest" else f"?sort={sort}"
        index_url = ("https://knowyourmeme.com/memes" if page == 1 else f"https://knowyourmeme.com/memes/page/{page}") + suffix
        try:
            soup = BeautifulSoup(fetch(index_url), "html.parser")
        except Exception as exc:
            print(f"skip index {index_url}: {exc}", flush=True)
            break
        found = 0
        for link in soup.select("a.item[href]"):
            path = link.get("href") or ""
            if not path.startswith("/memes/") or path.startswith(("/memes/sites/", "/memes/types/", "/memes/subcultures/")):
                continue
            url = "https://knowyourmeme.com" + path
            if url not in seen:
                seen.add(url)
                urls.append(url)
                found += 1
                if len(urls) >= limit:
                    break
        print(f"index page {page}: {found} entries", flush=True)
        if not found:
            break
        page += 1
        time.sleep(0.2)
    return urls


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_entry(html: str, url: str) -> dict | None:
    soup = BeautifulSoup(html, "html.parser")
    title_node = soup.select_one("h1.entry-title") or soup.select_one("h1.content-title")
    body = soup.select_one("section.bodycopy")
    if not title_node or not body:
        return None
    title = clean_text(title_node.get_text(" "))
    sections: dict[str, list[str]] = {}
    current = None
    for node in body.find_all(["h2", "h3", "h4", "p"], recursive=True):
        if node.name in {"h2", "h3", "h4"}:
            current = clean_text(node.get_text(" ")).lower()
            continue
        if current is None or current in SKIP_SECTIONS:
            continue
        text = clean_text(node.get_text(" "))
        if len(text) >= 40:
            sections.setdefault(current, []).append(text)
    text_parts = []
    for section, paragraphs in sections.items():
        text_parts.append(section.title() + ":\n" + "\n".join(paragraphs[:8]))
    text = "\n\n".join(text_parts)
    if len(text) < 300:
        return None
    tags = [clean_text(a.get_text(" ")) for a in soup.select("#entry_tags a[data-tag]")]
    return {
        "id": stable_id("knowyourmeme", url),
        "source": "knowyourmeme",
        "url": url,
        "title": title,
        "tags": tags,
        "text": clamp_text(text, 12000),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Know Your Meme entry explanations.")
    parser.add_argument("--out", default="data/raw/knowyourmeme.jsonl")
    parser.add_argument("--max-pages", type=int, default=1000)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--sort", default="newest", choices=["newest", "views", "oldest", "chronological", "reverse-chronological", "comments"])
    parser.add_argument("--url", action="append", help="Specific entry URL to scrape; skips index crawling when provided.")
    args = parser.parse_args()

    urls = args.url or meme_urls(args.max_pages, args.sort)
    print(f"found {len(urls)} meme entry urls", flush=True)
    rows = []
    for index, url in enumerate(urls, 1):
        try:
            row = parse_entry(fetch(url), url)
            if row:
                rows.append(row)
        except Exception as exc:
            print(f"skip {url}: {exc}", flush=True)
        if index % 25 == 0:
            print(f"scraped {index}/{len(urls)}, kept {len(rows)}", flush=True)
        time.sleep(args.delay)
    count = jsonl_write(args.out, rows)
    print(f"wrote {count} Know Your Meme entries to {args.out}")


if __name__ == "__main__":
    main()

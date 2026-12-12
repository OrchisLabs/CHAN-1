from __future__ import annotations

import argparse
import json
import urllib.request

from .common import USER_AGENT, jsonl_write, stable_id
from .scrape_mediawiki import clean_wikitext

DEFAULT_URL = "https://huggingface.co/datasets/trentmkelly/soyjak-wiki/resolve/main/soyjakwiki.jsonl"


def rows_from_hf(url: str, max_pages: int | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    count = 0
    with urllib.request.urlopen(req, timeout=120) as response:
        for raw_line in response:
            if not raw_line.strip():
                continue
            row = json.loads(raw_line.decode("utf-8"))
            raw = row.get("text") or ""
            yield {
                "id": stable_id("soyjakwiki", row.get("page_id"), row.get("revision_id")),
                "source": "mediawiki",
                "dataset": "trentmkelly/soyjak-wiki",
                "license": "CC-BY-SA-4.0",
                "wiki": "https://soyjakwiki.org",
                "page_id": row.get("page_id"),
                "title": row.get("title"),
                "url": row.get("url"),
                "timestamp": row.get("timestamp"),
                "is_redirect": row.get("is_redirect"),
                "redirect_target": row.get("redirect_target"),
                "categories": row.get("categories") or [],
                "text": clean_wikitext(raw),
                "raw_wikitext": raw,
            }
            count += 1
            if max_pages is not None and count >= max_pages:
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest the public CC-BY-SA Soyjak Wiki dump from Hugging Face.")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out", default="data/raw/soyjakwiki.jsonl")
    parser.add_argument("--max-pages", type=int, default=None)
    args = parser.parse_args()
    count = jsonl_write(args.out, rows_from_hf(args.url, args.max_pages))
    print(f"wrote {count} pages to {args.out}")


if __name__ == "__main__":
    main()

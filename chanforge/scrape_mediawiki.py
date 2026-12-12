from __future__ import annotations

import argparse
import re
import time
from urllib.parse import urlencode

from .common import jsonl_write, request_json, stable_id

WIKI_LINK_RE = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]")
TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
TAG_RE = re.compile(r"<[^>]+>")


def clean_wikitext(text: str) -> str:
    for _ in range(4):
        text = TEMPLATE_RE.sub("", text)
    text = TAG_RE.sub("", text)
    text = WIKI_LINK_RE.sub(r"\1", text)
    text = re.sub(r"'{2,5}", "", text)
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("|") or line.startswith("!"):
            continue
        line = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", line)
        line = re.sub(r"^[*#:]+\s*", "", line)
        if line:
            lines.append(line)
    return "\n".join(lines)


def scrape_mediawiki(api: str, max_pages: int | None, delay: float, namespace: int = 0) -> list[dict]:
    rows = []
    continuation: str | None = None
    while max_pages is None or len(rows) < max_pages:
        params = {
            "action": "query",
            "format": "json",
            "generator": "allpages",
            "gapnamespace": namespace,
            "gaplimit": "max",
            "prop": "revisions|info",
            "rvprop": "content",
            "rvslots": "main",
            "inprop": "url",
        }
        if continuation:
            params["apcontinue"] = continuation
        data = request_json(f"{api}?{urlencode(params)}")
        for page in (data.get("query") or {}).get("pages", {}).values():
            revisions = page.get("revisions") or []
            raw = ""
            if revisions:
                slots = revisions[0].get("slots") or {}
                main = slots.get("main") or {}
                raw = main.get("*") or main.get("content") or ""
            rows.append(
                {
                    "id": stable_id(api, page.get("pageid")),
                    "source": "mediawiki",
                    "wiki": api.split("/api.php")[0],
                    "page_id": page.get("pageid"),
                    "title": page.get("title"),
                    "url": page.get("fullurl"),
                    "text": clean_wikitext(raw),
                    "raw_wikitext": raw,
                }
            )
            if max_pages is not None and len(rows) >= max_pages:
                break
        continuation = (data.get("continue") or {}).get("apcontinue")
        if not continuation:
            break
        time.sleep(delay)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape public MediaWiki pages into JSONL through the official API.")
    parser.add_argument("--api", default="https://soysylum.org/api.php")
    parser.add_argument("--out", default="data/raw/mediawiki.jsonl")
    parser.add_argument("--max-pages", type=int, default=100)
    parser.add_argument("--namespace", type=int, default=0)
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()

    max_pages = None if args.max_pages == 0 else args.max_pages
    rows = scrape_mediawiki(args.api, max_pages, max(0.2, args.delay), args.namespace)
    count = jsonl_write(args.out, rows)
    print(f"wrote {count} pages to {args.out}")


if __name__ == "__main__":
    main()

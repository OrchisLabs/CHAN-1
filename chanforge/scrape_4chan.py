from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable
from pathlib import Path

from .common import jsonl_write, request_json, stable_id, strip_markup

API = "https://a.4cdn.org"


def boards() -> list[str]:
    data = request_json(f"{API}/boards.json")
    return [b["board"] for b in data.get("boards", [])]


def scrape_board(board: str, max_threads: int | None, delay: float, include_archive: bool = False, skip_thread_ids: set[int] | None = None, after_thread_id: int = 0) -> Iterable[dict]:
    catalog = request_json(f"{API}/{board}/catalog.json")
    thread_ids: list[int] = []
    skipped = skip_thread_ids or set()
    for page in catalog:
        for thread in page.get("threads", []):
            no = thread.get("no")
            if isinstance(no, int) and no not in skipped and no > after_thread_id:
                thread_ids.append(no)
    if include_archive:
        try:
            for no in request_json(f"{API}/{board}/archive.json"):
                if isinstance(no, int) and no not in thread_ids and no not in skipped and no > after_thread_id:
                    thread_ids.append(no)
        except RuntimeError:
            pass
    if max_threads is not None:
        thread_ids = thread_ids[:max_threads]

    for index, thread_id in enumerate(thread_ids, 1):
        try:
            data = request_json(f"{API}/{board}/thread/{thread_id}.json")
        except RuntimeError as exc:
            yield {"source": "4chan", "board": board, "thread_id": thread_id, "error": str(exc)}
            continue
        posts = []
        for post in data.get("posts", []):
            text = strip_markup(post.get("com"))
            posts.append(
                {
                    "id": post.get("no"),
                    "time": post.get("time"),
                    "name": post.get("name") or "Anonymous",
                    "text": text,
                    "reply_to": post.get("resto") or None,
                    "is_op": post.get("resto") == 0,
                }
            )
        yield {
            "id": stable_id("4chan", board, thread_id),
            "source": "4chan",
            "board": board,
            "thread_id": thread_id,
            "url": f"https://boards.4chan.org/{board}/thread/{thread_id}",
            "posts": posts,
        }
        if index < len(thread_ids):
            time.sleep(delay)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape public 4chan JSON API text into JSONL threads.")
    parser.add_argument("--out", default="data/raw/4chan.jsonl")
    parser.add_argument("--boards", nargs="*", help="Boards such as g vg a pol. Omit for every board.")
    parser.add_argument("--max-boards", type=int, default=None)
    parser.add_argument("--max-threads-per-board", type=int, default=10)
    parser.add_argument("--delay", type=float, default=1.05, help="Seconds between thread fetches; keep >=1.")
    parser.add_argument("--include-archive", action="store_true", help="Also fetch board archive IDs when 4chan exposes them; this can mean months of scraping.")
    parser.add_argument("--skip-file", action="append", help="Existing 4chan thread JSONL whose thread IDs should not be fetched again; may be repeated.")
    parser.add_argument("--after-id-file", help="Existing 4chan thread JSONL; only fetch thread IDs newer than the max ID seen per board in that file.")
    parser.add_argument("--append", action="store_true", help="Append to the output file instead of replacing it.")
    args = parser.parse_args()

    skip_thread_ids = {}
    for skip_file in args.skip_file or []:
        if not Path(skip_file).exists():
            continue
        with Path(skip_file).open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    thread_id = row.get("thread_id")
                    board = row.get("board")
                except json.JSONDecodeError:
                    continue
                if isinstance(thread_id, int) and board:
                    skip_thread_ids.setdefault(board, set()).add(thread_id)

    after_thread_ids = {}
    if args.after_id_file and Path(args.after_id_file).exists():
        with Path(args.after_id_file).open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    thread_id = row.get("thread_id")
                    board = row.get("board")
                except json.JSONDecodeError:
                    continue
                if isinstance(thread_id, int) and board:
                    after_thread_ids[board] = max(after_thread_ids.get(board, 0), thread_id)

    selected = args.boards or boards()
    if args.max_boards is not None:
        selected = selected[: args.max_boards]
    delay = max(1.0, args.delay)
    def rows():
        for board in selected:
            print(f"scraping /{board}/", flush=True)
            try:
                yield from scrape_board(board, args.max_threads_per_board, delay, args.include_archive, skip_thread_ids.get(board, set()), after_thread_ids.get(board, 0))
            except RuntimeError as exc:
                print(f"skipping /{board}/: {exc}", flush=True)

    count = jsonl_write(Path(args.out), rows(), append=args.append)
    print(f"wrote {count} threads to {args.out}")


if __name__ == "__main__":
    main()

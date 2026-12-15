from __future__ import annotations

import hashlib
import html
import json
import re
import time
from pathlib import Path
from typing import Any, Iterable

USER_AGENT = "chanforge/0.1 personal-research (+https://app.devin.ai)"

POST_RE = re.compile(r"<br\s*/?>|\n", re.I)
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"[ \t]+")


def jsonl_write(path: str | Path, rows: Iterable[dict[str, Any]], append: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a" if append else "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def jsonl_read(path: str | Path) -> Iterable[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def stable_id(*parts: object) -> str:
    return hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:24]


def strip_markup(text: str | None) -> str:
    if not text:
        return ""
    text = POST_RE.sub("\n", text)
    text = html.unescape(TAG_RE.sub("", text))
    return "\n".join(WS_RE.sub(" ", line).strip() for line in text.splitlines() if line.strip())


def request_json(url: str, timeout: int = 30, retries: int = 3, sleep: float = 1.0) -> Any:
    import urllib.error
    import urllib.request

    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            if attempt + 1 < retries:
                time.sleep(sleep * (attempt + 1))
    raise RuntimeError(f"GET failed for {url}: {last}")


def clamp_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    return cut[: cut.rfind(" ")].rstrip() + "…"

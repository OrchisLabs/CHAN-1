from __future__ import annotations

import argparse
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from .common import USER_AGENT, clamp_text, jsonl_write, stable_id
from .mine_github import CODE_EXTENSIONS, PRIMARY_CODE_EXTENSIONS, SKIP_DIRS, SKIP_FILES

API_ROOT = "https://appstore-api.rebble.io/api/v1/"
PARAMS = "image_ratio=1&platform=basalt&hardware=basalt&firmware_version=4.0.0"


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=40) as response:
        return json.loads(response.read().decode())


def catalog_rows(min_hearts: int, delay: float) -> list[dict]:
    categories: dict[str, str] = {}
    for home in ("apps", "faces"):
        data = fetch_json(f"{API_ROOT}home/{home}?{PARAMS}")
        for category in data.get("categories", []):
            categories[category["slug"]] = category.get("name") or category["slug"]
        time.sleep(delay)

    rows: dict[str, dict] = {}
    for slug, category_name in categories.items():
        offset = 0
        while True:
            url = f"{API_ROOT}apps/category/{slug}?sort=hearts&{PARAMS}&filter_hardware=false&limit=100&offset={offset}"
            data = fetch_json(url)
            apps = data.get("data") or []
            print(f"catalog {slug} offset {offset}: {len(apps)}", flush=True)
            if not apps:
                break
            reached_cutoff = False
            for app in apps:
                if (app.get("hearts") or 0) < min_hearts:
                    reached_cutoff = True
                    continue
                source = (app.get("source") or "").strip()
                row = {
                    "id": app.get("id"),
                    "title": app.get("title"),
                    "type": app.get("type"),
                    "category": app.get("category") or category_name,
                    "hearts": app.get("hearts") or 0,
                    "author": app.get("author"),
                    "source": source,
                    "website": app.get("website"),
                    "store_url": (app.get("links") or {}).get("share"),
                    "description": clamp_text(app.get("description") or "", 2000),
                }
                rows[row["id"]] = row
            if reached_cutoff or not (data.get("links") or {}).get("nextPage"):
                break
            offset += len(apps)
            time.sleep(delay)
    return sorted(rows.values(), key=lambda row: row["hearts"], reverse=True)


def parse_source_repo(url: str) -> dict | None:
    if not url:
        return None
    parsed = urllib.parse.urlparse(url if "://" in url else "https://" + url)
    host = parsed.netloc.lower().removeprefix("www.")
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        return None
    owner, repo = parts[0], parts[1].removesuffix(".git")
    if host in {"github.com", "gist.github.com"} and host != "gist.github.com":
        return {"host": "github", "owner": owner, "repo": repo, "full_name": f"{owner}/{repo}"}
    if host == "codeberg.org":
        return {"host": "codeberg", "owner": owner, "repo": repo, "full_name": f"{owner}/{repo}"}
    if host == "gitlab.com":
        return {"host": "gitlab", "owner": owner, "repo": repo, "full_name": f"{owner}/{repo}"}
    return None


def download_archive(repo: dict, max_bytes: int) -> tuple[bytes, str] | None:
    branches = ("main", "master")
    if repo["host"] == "github":
        urls = [f"https://codeload.github.com/{repo['owner']}/{repo['repo']}/zip/{branch}" for branch in branches]
    elif repo["host"] == "codeberg":
        urls = [f"https://codeberg.org/{repo['owner']}/{repo['repo']}/archive/{branch}.zip" for branch in branches]
    elif repo["host"] == "gitlab":
        urls = [f"https://gitlab.com/{repo['owner']}/{repo['repo']}/-/archive/{branch}/{repo['repo']}-{branch}.zip" for branch in branches]
    else:
        return None
    for branch, url in zip(branches, urls):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as response:
                data = response.read(max_bytes + 1)
            if len(data) <= max_bytes and data.startswith(b"PK"):
                return data, branch
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
            continue
    return None


def scan_source_archive(blob: bytes, repo: dict, max_files: int, max_file_chars: int) -> list[dict]:
    rows = []
    candidates = []
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for info in zf.infolist():
            if info.is_dir() or info.file_size > max_file_chars * 4:
                continue
            parts = Path(info.filename).parts
            if len(parts) < 2 or any(part in SKIP_DIRS for part in parts[1:-1]):
                continue
            path = str(Path(*parts[1:]))
            ext = Path(path).suffix.lower()
            if ext not in CODE_EXTENSIONS or Path(path).name in SKIP_FILES:
                continue
            priority = 0 if ext in PRIMARY_CODE_EXTENSIONS else 1
            lowered = [part.lower() for part in parts[1:-1]]
            source_rank = 0 if any(part in {"source", "src", "lib", "app", "packages"} for part in lowered) else 1
            if "docs" in lowered or "examples" in lowered or path.startswith("."):
                source_rank += 1
            candidates.append((source_rank, priority, path, info))
        candidates.sort(key=lambda item: item[:3])
        for _, _, path, info in candidates[:max_files]:
            try:
                text = zf.read(info).decode("utf-8", "replace")
            except Exception:
                continue
            rows.append(
                {
                    "id": stable_id(repo["full_name"], path),
                    "source": "github_code",
                    "repo": repo["full_name"],
                    "repo_url": repo["source_url"],
                    "stars": 0,
                    "license": None,
                    "path": path,
                    "language": Path(path).suffix.lower().lstrip("."),
                    "text": clamp_text(text, max_file_chars),
                    "pebble_app_titles": repo["app_titles"],
                    "pebble_store_hearts": repo["max_hearts"],
                }
            )
    return rows


def mine_catalog_repos(apps: list[dict], max_files: int, max_file_chars: int, max_archive_mb: int, delay: float) -> list[dict]:
    repos: dict[tuple[str, str], dict] = {}
    for app in apps:
        repo = parse_source_repo(app.get("source") or "")
        if not repo:
            continue
        key = (repo["host"], repo["full_name"].lower())
        if key not in repos:
            repo["source_url"] = app["source"]
            repo["app_titles"] = []
            repo["max_hearts"] = 0
            repos[key] = repo
        repos[key]["app_titles"].append(app["title"])
        repos[key]["max_hearts"] = max(repos[key]["max_hearts"], app.get("hearts") or 0)

    rows = []
    for repo in repos.values():
        print(f"scan store repo {repo['host']}:{repo['full_name']}", flush=True)
        downloaded = download_archive(repo, max_archive_mb * 1024 * 1024)
        if not downloaded:
            print(f"scan failed for {repo['full_name']}: archive unavailable or too large", flush=True)
            continue
        blob, branch = downloaded
        repo["branch"] = branch
        try:
            rows.extend(scan_source_archive(blob, repo, max_files, max_file_chars))
        except Exception as exc:
            print(f"scan failed for {repo['full_name']}: {exc}", flush=True)
        time.sleep(delay)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape the Rebble/Pebble app-store catalog and mine source-linked app repositories.")
    parser.add_argument("--catalog-out", default="data/raw/pebble_store_catalog.jsonl")
    parser.add_argument("--code-out", default="data/raw/pebble_store_code.jsonl")
    parser.add_argument("--min-hearts", type=int, default=50)
    parser.add_argument("--max-files-per-repo", type=int, default=40)
    parser.add_argument("--max-file-chars", type=int, default=16000)
    parser.add_argument("--max-archive-mb", type=int, default=25)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--catalog-only", action="store_true")
    args = parser.parse_args()

    apps = catalog_rows(args.min_hearts, args.delay)
    count = jsonl_write(args.catalog_out, apps)
    print(f"wrote {count} catalog apps with >= {args.min_hearts} hearts to {args.catalog_out}")
    if args.catalog_only:
        return
    rows = mine_catalog_repos(apps, args.max_files_per_repo, args.max_file_chars, args.max_archive_mb, args.delay)
    count = jsonl_write(args.code_out, rows)
    print(f"wrote {count} source files to {args.code_out}")


if __name__ == "__main__":
    main()

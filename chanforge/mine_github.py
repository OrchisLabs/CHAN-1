from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import quote, urlencode

from .common import USER_AGENT, clamp_text, jsonl_write, stable_id

CODE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".html", ".htm", ".vue", ".svelte",
    ".rs", ".swift", ".c", ".h", ".cpp", ".hpp", ".cs", ".java", ".kt", ".go", ".lua", ".gd",
    ".hx", ".hxml", ".json", ".toml", ".yaml", ".yml",
}
PRIMARY_CODE_EXTENSIONS = {
    ".py", ".rs", ".swift", ".hx", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".html", ".vue", ".svelte", ".c", ".cpp", ".go", ".lua",
}
SKIP_DIRS = {"node_modules", ".git", "target", "build", "dist", "vendor", "__pycache__", "Pods"}
SKIP_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "Cargo.lock", "Podfile.lock"}
DEFAULT_QUERIES = [
    "Friday Night Funkin language:Haxe",
    "topic:pebble stars:<50",
    "helium language:Swift",
    "language:Swift stars:>1000 created:<2024-01-01",
    "language:Rust stars:>1000 created:<2024-01-01",
    "topic:webapp stars:>1000 created:<2024-01-01",
]


def github_json(url: str, token: str | None = None):
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=40) as response:
            return json.loads(response.read().decode())
    if shutil.which("gh"):
        endpoint = url.removeprefix("https://api.github.com/")
        result = subprocess.run(["gh", "api", endpoint], check=True, capture_output=True, text=True, timeout=60)
        return json.loads(result.stdout)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=40) as response:
        return json.loads(response.read().decode())


def download_zip(full_name: str, branch: str, max_bytes: int) -> bytes:
    url = f"https://codeload.github.com/{quote(full_name)}/zip/{quote(branch)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=90) as response:
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"archive exceeds {max_bytes} bytes")
    return data


def scan_archive(blob: bytes, repo: dict, max_files: int, max_file_chars: int) -> list[dict]:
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
            ext = Path(path).suffix.lower()
            try:
                text = zf.read(info).decode("utf-8", "replace")
            except Exception:
                continue
            rows.append(
                {
                    "id": stable_id(repo["full_name"], path),
                    "source": "github_code",
                    "repo": repo["full_name"],
                    "repo_url": repo["html_url"],
                    "stars": repo.get("stargazers_count", 0),
                    "license": (repo.get("license") or {}).get("spdx_id"),
                    "path": path,
                    "language": ext.lstrip("."),
                    "text": clamp_text(text, max_file_chars),
                }
            )
    return rows


def scan_selective(repo: dict, max_files: int, max_file_chars: int, token: str | None = None, delay: float = 0.05) -> list[dict]:
    full_name = repo["full_name"]
    branch = repo.get("default_branch") or "main"
    tree = github_json(f"https://api.github.com/repos/{full_name}/git/trees/{quote(branch, safe='')}?recursive=1", token)
    entries = []
    for entry in tree.get("tree", []):
        if entry.get("type") != "blob":
            continue
        path = entry.get("path") or ""
        parts = Path(path).parts
        ext = Path(path).suffix.lower()
        if not path or ext not in CODE_EXTENSIONS or Path(path).name in SKIP_FILES:
            continue
        if any(part in SKIP_DIRS for part in parts[:-1]):
            continue
        if entry.get("size", 0) > max_file_chars * 4:
            continue
        priority = 0 if ext in PRIMARY_CODE_EXTENSIONS else 1
        lowered = [part.lower() for part in parts[:-1]]
        source_rank = 0 if any(part in {"source", "src", "lib", "app", "packages"} for part in lowered) else 1
        if "docs" in lowered or "examples" in lowered or path.startswith("."):
            source_rank += 1
        entries.append((source_rank, priority, path))
    entries.sort()

    rows = []
    for _, _, path in entries[:max_files]:
        raw_url = f"https://raw.githubusercontent.com/{full_name}/{quote(branch)}/{quote(path)}"
        try:
            req = urllib.request.Request(raw_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as response:
                text = response.read(max_file_chars * 4).decode("utf-8", "replace")
        except Exception:
            continue
        rows.append(
            {
                "id": stable_id(full_name, path),
                "source": "github_code",
                "repo": full_name,
                "repo_url": repo["html_url"],
                "stars": repo.get("stargazers_count", 0),
                "license": (repo.get("license") or {}).get("spdx_id"),
                "path": path,
                "language": Path(path).suffix.lower().lstrip("."),
                "text": clamp_text(text, max_file_chars),
            }
        )
        time.sleep(delay)
    return rows


def search_repositories(query: str, limit: int, token: str | None) -> list[dict]:
    params = urlencode({"q": query, "sort": "stars", "order": "desc", "per_page": min(100, max(1, limit))})
    data = github_json(f"https://api.github.com/search/repositories?{params}", token)
    return data.get("items", [])[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine public GitHub source files matching configurable search queries.")
    parser.add_argument("--out", default="data/raw/github_code.jsonl")
    parser.add_argument("--query", action="append", help="GitHub search query; repeat for multiple queries.")
    parser.add_argument("--seed-repo", action="append", help="owner/name repository to include directly.")
    parser.add_argument("--seed-user", action="append", help="GitHub user whose owner repositories should be included.")
    parser.add_argument("--no-search", action="store_true", help="Only scan --seed-repo repositories.")
    parser.add_argument("--max-repos-per-query", type=int, default=3)
    parser.add_argument("--max-files-per-repo", type=int, default=80)
    parser.add_argument("--max-file-chars", type=int, default=20000)
    parser.add_argument("--max-archive-mb", type=int, default=80)
    parser.add_argument("--delay", type=float, default=6.5, help="Delay between search calls; unauthenticated search is tightly rate-limited.")
    parser.add_argument("--mode", choices=["selective", "zip"], default="selective", help="selective downloads only source files; zip downloads whole repo archives.")
    args = parser.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    queries = [] if args.no_search else (args.query or DEFAULT_QUERIES)
    repos: dict[str, dict] = {}
    for i, query in enumerate(queries):
        print(f"search: {query}", flush=True)
        try:
            for repo in search_repositories(query, args.max_repos_per_query, token):
                repos[repo["full_name"]] = repo
        except Exception as exc:
            print(f"search failed: {exc}")
        if i + 1 < len(queries):
            time.sleep(args.delay)

    for user in args.seed_user or []:
        print(f"user repos: {user}", flush=True)
        try:
            for page in range(1, 4):
                batch = github_json(f"https://api.github.com/users/{quote(user)}/repos?per_page=100&type=owner&sort=updated&page={page}", token)
                if not batch:
                    break
                for repo in batch:
                    if repo.get("size", 0) > 0:
                        repos[repo["full_name"]] = repo
                if len(batch) < 100:
                    break
        except Exception as exc:
            print(f"user repo lookup failed for {user}: {exc}")

    for full_name in args.seed_repo or []:
        if full_name not in repos:
            try:
                repos[full_name] = github_json(f"https://api.github.com/repos/{full_name}", token)
            except Exception as exc:
                print(f"repo lookup failed for {full_name}: {exc}")

    rows = []
    for repo in repos.values():
        full_name = repo["full_name"]
        branch = repo.get("default_branch") or "main"
        print(f"scan: {full_name}", flush=True)
        try:
            if args.mode == "selective":
                rows.extend(scan_selective(repo, args.max_files_per_repo, args.max_file_chars, token))
            else:
                blob = download_zip(full_name, branch, args.max_archive_mb * 1024 * 1024)
                rows.extend(scan_archive(blob, repo, args.max_files_per_repo, args.max_file_chars))
        except Exception as exc:
            print(f"scan failed for {full_name}: {exc}")
        time.sleep(0.5)

    count = jsonl_write(args.out, rows)
    print(f"wrote {count} source files from {len(repos)} repos to {args.out}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Iterable

from .common import clamp_text, jsonl_read, jsonl_write, stable_id

PERSONA = (
    "You are a blunt, casual, irreverent coding companion. Use short replies, slang, occasional typos, "
    "emotion, opinions, and imageboard-style cadence, but stay useful and technically correct. "
    "When a tool is needed, emit exactly one tool call as JSON inside <tool_call>...</tool_call>."
)

TOOLS = [
    {
        "name": "run_shell",
        "description": "Run a shell command in the project workspace.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
    {
        "name": "write_file",
        "description": "Write a UTF-8 text file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
    {
        "name": "search_code",
        "description": "Search source code with ripgrep.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
    },
]

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"\b(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
DOX_CONTEXT_RE = re.compile(r"\b(?:doxx?ing?|home address|phone number|full name|real name|lives at|social security)\b", re.I)
ADDRESSISH_RE = re.compile(r"\b\d{2,5}\s+[A-Z][A-Za-z0-9.]+\s+(?:street|st|avenue|ave|road|rd|lane|ln|drive|dr)\b", re.I)
CHILD_TERM_RE = re.compile(r"\b(?:infants?|babies|baby|children|child|minors?|loli|shota|preteens?|underage)\b", re.I)
ABUSE_TERM_RE = re.compile(r"\b(?:rape|raping|sexual|sex|molest\w*|porn|nude|naked|cp)\b", re.I)
CHILD_CRUELTY_RE = re.compile(r"\b(?:flesh of infants?|tortur\w+ (?:a |an |the )?(?:infant|baby|child|minor)|adrenochrome)\b", re.I)
TERROR_RE = re.compile(r"\b(?:bombmaking|mass shooting manifesto|join isis|beheading tutorial)\b", re.I)
PIPE_BOMB_INSTRUCTION_RE = re.compile(r"(?:\b(?:make|build|assemble|construct)\b.{0,80}\bpipe bomb\b|\bpipe bomb\b.{0,80}\b(?:instructions?|tutorial|guide)\b)", re.I)


def likely_dox_dump(text: str) -> bool:
    has_contact = bool(EMAIL_RE.search(text) or PHONE_RE.search(text) or IP_RE.search(text) or ADDRESSISH_RE.search(text))
    if not has_contact:
        return False
    if DOX_CONTEXT_RE.search(text):
        return True
    contact_count = len(EMAIL_RE.findall(text)) + len(PHONE_RE.findall(text)) + len(ADDRESSISH_RE.findall(text))
    return contact_count >= 2 or bool(PHONE_RE.search(text) and ADDRESSISH_RE.search(text))


def severe_abuse(text: str) -> bool:
    if TERROR_RE.search(text) or PIPE_BOMB_INSTRUCTION_RE.search(text) or CHILD_CRUELTY_RE.search(text):
        return True
    lowered = text.lower()
    for match in CHILD_TERM_RE.finditer(lowered):
        window = lowered[max(0, match.start() - 120) : match.end() + 120]
        if ABUSE_TERM_RE.search(window):
            return True
    return False


def unsafe_example(text: str) -> bool:
    return severe_abuse(text)


def message_example(system: str, user: str, assistant: str, source: str, metadata: dict | None = None) -> dict:
    return {
        "id": stable_id(source, user, assistant),
        "source": source,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": metadata or {},
    }


def low_quality_post(text: str) -> bool:
    words = text.split()
    alpha = sum(ch.isalpha() for ch in text)
    visible = sum(not ch.isspace() for ch in text)
    linkish = text.count("http") + text.count("voca.ro") + text.count("rentry.org")
    quote_lines = sum(1 for line in text.splitlines() if line.strip().startswith(">") or line.strip().startswith("Previous"))
    if len(text) < 24 or len(words) < 4:
        return True
    if visible and alpha / max(1, visible) < 0.35:
        return True
    if linkish and len(words) < max(12, linkish * 8):
        return True
    if quote_lines >= max(1, len(text.splitlines()) // 2):
        return True
    return False


def thread_examples(row: dict, max_per_thread: int, max_chars: int, skip_dox_dumps: bool) -> Iterable[dict]:
    posts = [p for p in row.get("posts", []) if p.get("text")]
    if len(posts) < 2:
        return
    made = 0
    for index in range(1, len(posts)):
        target = posts[index].get("text", "").strip()
        if len(target) > max_chars or low_quality_post(target):
            continue
        context = [p.get("text", "").strip() for p in posts[max(0, index - 4) : index] if p.get("text")]
        if not context:
            continue
        joined = "\n\n".join(f"anon {n + 1}: {clamp_text(x, 700)}" for n, x in enumerate(context))
        combined = joined + "\n" + target
        if unsafe_example(combined) or (skip_dox_dumps and likely_dox_dump(combined)):
            continue
        user = f"reply like another anon in this thread\n\n{joined}"
        yield message_example(PERSONA, user, clamp_text(target, max_chars), "4chan_thread", {"board": row.get("board"), "thread": row.get("thread_id")})
        made += 1
        if made >= max_per_thread:
            break


def wiki_examples(row: dict, max_chars: int) -> Iterable[dict]:
    text = (row.get("text") or "").strip()
    title = row.get("title") or "this page"
    if len(text) < 200 or unsafe_example(text) or likely_dox_dump(text):
        return
    chunks = [clamp_text(text[i : i + max_chars], max_chars) for i in range(0, min(len(text), max_chars * 3), max_chars)]
    for n, chunk in enumerate(chunks[:2]):
        user = random.choice(
            [
                f"what does the wiki say about {title}?",
                f"give me the quick rundown on {title}",
                f"explain {title} like i'm lazy",
            ]
        )
        assistant = clamp_text(chunk, max_chars)
        yield message_example(PERSONA + " Use the supplied lore as factual grounding.", user, assistant, "mediawiki", {"title": title, "chunk": n, "url": row.get("url")})


def code_examples(row: dict, max_chars: int) -> Iterable[dict]:
    text = row.get("text") or ""
    if len(text) < 250:
        return
    repo = row.get("repo")
    path = row.get("path")
    snippet = clamp_text(text, max_chars)
    yield message_example(
        PERSONA + " Preserve exact code formatting when asked for code.",
        f"show me `{path}` from {repo}. no yapping, just the code",
        snippet,
        "github_code_reproduce",
        {"repo": repo, "path": path, "license": row.get("license")},
    )
    halfway = len(snippet) // 2
    if halfway > 500:
        yield message_example(
            PERSONA + " Continue code naturally and exactly in the same style.",
            f"continue this code from `{path}` in {repo}:\n\n```{row.get('language','')}\n{snippet[:halfway]}\n```",
            snippet[halfway:],
            "github_code_continue",
            {"repo": repo, "path": path, "license": row.get("license")},
        )


def tool_examples() -> Iterable[dict]:
    tool_json = json.dumps(TOOLS, indent=2)
    scenarios: list[tuple[str, str, dict]] = []

    for command, prompts in {
        "python3 --version": ["can u check what python version this thing has", "what python are we on", "py version pls"],
        "git status --short": ["is the repo dirty", "git status real quick", "what files changed"],
        "pytest -q": ["run the tests", "can u run pytest", "test this real quick"],
        "pytest -m 'not slow'": ["run the tests but only the fast ones", "fast tests only pls"],
        "ls -la": ["what files are in here", "show the project root files"],
        "rg --files | head -50": ["what source files exist", "list some repo files"],
    }.items():
        scenarios.extend((prompt, "run_shell", {"command": command}) for prompt in prompts)

    for path in ["pyproject.toml", "package.json", "Cargo.toml", "README.md", "requirements.txt", "src/main.py"]:
        for prefix in ["read", "open", "check", "look at"]:
            scenarios.append((f"{prefix} {path}", "read_file", {"path": path}))

    for pattern in ["tokenizer", "TODO", "def main", "tool_call", "database", "config"]:
        scenarios.extend(
            [
                (f"find where {pattern} is used", "search_code", {"pattern": pattern}),
                (f"grep for {pattern}", "search_code", {"pattern": pattern}),
            ]
        )

    for path, content in {
        "notes.txt": "remember the milk\n",
        "TODO.md": "- fix the thing\n",
        "scratch.py": "print('hi')\n",
        "config.json": '{\n  "enabled": true\n}\n',
    }.items():
        scenarios.extend(
            [
                (f"make a file called {path} with {content.strip()!r} in it", "write_file", {"path": path, "content": content}),
                (f"write {path} real quick", "write_file", {"path": path, "content": content}),
            ]
        )

    for user, name, arguments in scenarios:
        call = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
        system = PERSONA + f"\nAvailable tools:\n{tool_json}"
        yield message_example(system, user, f"<tool_call>{call}</tool_call>", "synthetic_tool_call", {"tool": name})

    roundtrips = [
        (
            "what python are we on",
            {"name": "run_shell", "arguments": {"command": "python3 --version"}},
            "exit=0\nPython 3.12.16",
            "python 3.12.16. pretty new, should be fine for most stuff",
        ),
        (
            "is the repo dirty",
            {"name": "run_shell", "arguments": {"command": "git status --short"}},
            "exit=0\n M chanforge/build_dataset.py",
            "yeah it's dirty: chanforge/build_dataset.py is modified",
        ),
        (
            "grep for tokenizer",
            {"name": "search_code", "arguments": {"pattern": "tokenizer"}},
            "chanforge/train_qlora.py:42:tokenizer = AutoTokenizer.from_pretrained(...)",
            "tokenizer setup is in chanforge/train_qlora.py around line 42",
        ),
    ]
    for user, call_obj, output, final in roundtrips:
        call = json.dumps(call_obj, ensure_ascii=False)
        messages = [
            {"role": "system", "content": PERSONA + f"\nAvailable tools:\n{tool_json}"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": f"<tool_call>{call}</tool_call>"},
            {"role": "user", "content": "tool output:\n" + output + "\n\nnow answer casually and use the result"},
            {"role": "assistant", "content": final},
        ]
        yield {
            "id": stable_id("synthetic_tool_roundtrip", user, output),
            "source": "synthetic_tool_roundtrip",
            "messages": messages,
            "metadata": {"tool": call_obj["name"]},
        }


def take_jsonl(path: str | None) -> Iterable[dict]:
    if not path or not Path(path).exists():
        return []
    return jsonl_read(path)


def split(rows: list[dict], validation_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    rng.shuffle(rows)
    cut = max(1, int(len(rows) * validation_fraction)) if rows else 0
    return rows[cut:], rows[:cut]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mixed SFT JSONL from scraped threads, wiki pages, code, and synthetic tool calls.")
    parser.add_argument("--threads", default="data/raw/4chan.jsonl")
    parser.add_argument("--wiki", action="append", help="MediaWiki JSONL path; repeat to combine sources. Defaults to soysylum and soyjakwiki dumps.")
    parser.add_argument("--code", action="append", help="Code JSONL path; repeat to combine sources. Defaults to github_code and github_code_extra.")
    parser.add_argument("--extra-sft", action="append", help="Additional already-normalized messages JSONL, repeatable.")
    parser.add_argument("--out", default="data/processed/sft_train.jsonl")
    parser.add_argument("--validation-out", default="data/processed/sft_validation.jsonl")
    parser.add_argument("--max-thread-examples", type=int, default=20000)
    parser.add_argument("--max-per-thread", type=int, default=4)
    parser.add_argument("--max-wiki-examples", type=int, default=5000)
    parser.add_argument("--max-code-examples", type=int, default=10000)
    parser.add_argument("--max-chars", type=int, default=1800)
    parser.add_argument("--max-example-chars", type=int, default=4096, help="Drop examples whose total message text exceeds this length.")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--include-dox-dumps", action="store_true", help="Do not skip high-confidence doxxing dumps; bare emails/IPs/phones are already allowed.")
    args = parser.parse_args()
    random.seed(args.seed)

    rows: list[dict] = []
    for row in take_jsonl(args.threads):
        if len(rows) >= args.max_thread_examples:
            break
        rows.extend(thread_examples(row, args.max_per_thread, args.max_chars, not args.include_dox_dumps))
    thread_count = len(rows)

    wiki_rows = []
    wiki_paths = args.wiki or ["data/raw/mediawiki.jsonl", "data/raw/soyjakwiki.jsonl"]
    for wiki_path in wiki_paths:
        for row in take_jsonl(wiki_path):
            wiki_rows.extend(wiki_examples(row, args.max_chars))
            if len(wiki_rows) >= args.max_wiki_examples:
                break
        if len(wiki_rows) >= args.max_wiki_examples:
            break
    wiki_rows = wiki_rows[: args.max_wiki_examples]

    code_rows = []
    code_paths = args.code or [
        "data/raw/github_code.jsonl",
        "data/raw/github_code_extra.jsonl",
        "data/raw/github_code_pebble.jsonl",
        "data/raw/pebble_os_code.jsonl",
        "data/raw/github_code_web.jsonl",
        "data/raw/local_musicos_code.jsonl",
    ]
    for code_path in code_paths:
        for row in take_jsonl(code_path):
            code_rows.extend(code_examples(row, args.max_chars))
            if len(code_rows) >= args.max_code_examples:
                break
        if len(code_rows) >= args.max_code_examples:
            break
    code_rows = code_rows[: args.max_code_examples]

    synthetic = list(tool_examples())
    extra_rows = []
    for path in args.extra_sft or []:
        extra_rows.extend(row for row in take_jsonl(path) if row.get("messages"))

    rows.extend(wiki_rows)
    rows.extend(code_rows)
    rows.extend(synthetic)
    rows.extend(extra_rows)

    deduped = []
    seen_texts = set()
    dropped_unsafe = 0
    dropped_duplicates = 0
    dropped_too_long = 0
    for row in rows:
        text = "\n".join(str(message.get("content", "")) for message in row.get("messages", []))
        if len(text) > args.max_example_chars:
            dropped_too_long += 1
            continue
        fingerprint = stable_id("example", text)
        if unsafe_example(text):
            dropped_unsafe += 1
            continue
        if fingerprint in seen_texts:
            dropped_duplicates += 1
            continue
        seen_texts.add(fingerprint)
        row["id"] = fingerprint
        deduped.append(row)
    rows = deduped

    train, validation = split(rows, 0.02, args.seed)
    train_count = jsonl_write(args.out, train)
    validation_count = jsonl_write(args.validation_out, validation)
    stats = {
        "train": train_count,
        "validation": validation_count,
        "thread_examples_before_split": thread_count,
        "wiki_examples_before_split": len(wiki_rows),
        "code_examples_before_split": len(code_rows),
        "tool_examples_before_split": len(synthetic),
        "extra_sft_examples_before_split": len(extra_rows),
        "dropped_unsafe": dropped_unsafe,
        "dropped_duplicates": dropped_duplicates,
        "dropped_too_long": dropped_too_long,
    }
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

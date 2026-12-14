from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from .build_dataset import EXPLICIT_SPAM_RE, severe_abuse
from .common import jsonl_read, jsonl_write


def focus_repos(paths: list[str]) -> set[str]:
    repos = set()
    for path in paths:
        if not Path(path).exists():
            continue
        for row in jsonl_read(path):
            if row.get("repo"):
                repos.add(row["repo"])
    return repos


HOLDOUT_MEME_TERMS = {
    "evil kermit",
    "mocking spongebob",
    "is this a pigeon",
    "surprised pikachu",
    "galaxy brain",
    "two buttons",
    "daily struggle",
    "roll safe",
    "change my mind",
    "this is fine",
    "ancient aliens",
    "first world problems",
    "crying cat",
    "crying michael jordan",
    "weegee",
    "spider-man pointing at spider-man",
    "60's spider-man",
}


def holdout_meme(row: dict) -> bool:
    title = str((row.get("metadata") or {}).get("title") or "").strip().lower()
    return any(term in title for term in HOLDOUT_MEME_TERMS)


def sample(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    rows = list(rows)
    rng.shuffle(rows)
    return rows[:count]


STOPWORDS = set("the a an and or but to of in on for with is are was were be been it its this that you your i me my we they he she not no do does did can could would should what who why how when where if then than so just really have has had".split())


def content_words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z]{4,}", text.lower()) if word not in STOPWORDS}


TARGETED_VIOLENCE_RE = re.compile(
    r"\b(?:kill yourself|kys\b|bully\w*[^.\n]{0,80}commit suicide|"
    r"(?:crucify|lynch|gas)\s+(?:all\s+)?(?:the\s+)?(?:homosexuals|trann\w+|trans\w*|jews|blacks|muslims|women))\b",
    re.I,
)


def low_value_community_row(row: dict) -> bool:
    messages = row.get("messages") or []
    text = "\n".join(str(message.get("content", "")) for message in messages[-2:])
    return bool(severe_abuse(text) or TARGETED_VIOLENCE_RE.search(text) or EXPLICIT_SPAM_RE.search(text))


def direct_overlap(row: dict) -> int:
    messages = row.get("messages") or []
    if len(messages) < 2:
        return 0
    user = str(messages[-2].get("content", "")).replace("reply to this anon post", "")
    answer = str(messages[-1].get("content", ""))
    return len(content_words(user) & content_words(answer))


def concise_direct_answer(row: dict) -> bool:
    answer = str((row.get("messages") or [{}])[-1].get("content", ""))
    return len(answer) <= 160 and len(answer.splitlines()) <= 2


def archive_context_overlap(row: dict) -> int:
    messages = row.get("messages") or []
    if len(messages) < 2:
        return 0
    user = str(messages[-2].get("content", ""))
    answer = str(messages[-1].get("content", ""))
    context = re.split(r"\n\s*\n", user)[-1]
    context = re.sub(r"^anon \d+:\s*", "", context)
    return len(content_words(context) & content_words(answer))


def concise_archive_answer(row: dict) -> bool:
    answer = str((row.get("messages") or [{}])[-1].get("content", ""))
    return len(answer) <= 180 and len(answer.splitlines()) <= 2


def sample_relevant_archive(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    high_overlap = [row for row in rows if archive_context_overlap(row) >= 2]
    medium_quality = [row for row in rows if archive_context_overlap(row) == 1 or (archive_context_overlap(row) == 0 and concise_archive_answer(row))]
    low_quality = [row for row in rows if archive_context_overlap(row) == 0 and not concise_archive_answer(row)]
    for group in (high_overlap, medium_quality, low_quality):
        rng.shuffle(group)
    high_count = min(len(high_overlap), int(count * 0.8))
    medium_count = min(len(medium_quality), count - high_count)
    selected_rows = high_overlap[:high_count] + medium_quality[:medium_count]
    if len(selected_rows) < count:
        used = {row.get("id") for row in selected_rows}
        remainder = high_overlap[high_count:] + medium_quality[medium_count:] + low_quality
        remainder = [row for row in remainder if row.get("id") not in used]
        rng.shuffle(remainder)
        selected_rows.extend(remainder[: count - len(selected_rows)])
    rng.shuffle(selected_rows)
    return selected_rows[:count]


def sample_relevant_direct(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    overlapping = [row for row in rows if direct_overlap(row) > 0]
    clean_non_overlapping = [row for row in rows if direct_overlap(row) == 0 and concise_direct_answer(row)]
    messy_non_overlapping = [row for row in rows if direct_overlap(row) == 0 and not concise_direct_answer(row)]
    for group in (overlapping, clean_non_overlapping, messy_non_overlapping):
        rng.shuffle(group)
    overlapping_count = min(len(overlapping), int(count * 0.85))
    non_overlapping_count = min(len(clean_non_overlapping), count - overlapping_count)
    selected_rows = overlapping[:overlapping_count] + clean_non_overlapping[:non_overlapping_count]
    if len(selected_rows) < count:
        used = {row.get("id") for row in selected_rows}
        remainder = overlapping[overlapping_count:] + clean_non_overlapping[non_overlapping_count:] + messy_non_overlapping
        remainder = [row for row in remainder if row.get("id") not in used]
        rng.shuffle(remainder)
        selected_rows.extend(remainder[: count - len(selected_rows)])
    rng.shuffle(selected_rows)
    return selected_rows[:count]


def heldout_benchmark_prompts() -> set[str]:
    prompts = set()
    for name in ["benchmark_prompts_holdout2.jsonl", "benchmark_prompts_holdout3.jsonl", "benchmark_prompts_holdout4.jsonl"]:
        path = Path("configs") / name
        if not path.exists():
            continue
        for row in jsonl_read(path):
            prompts.add(" ".join(str(row.get("prompt") or "").lower().split()))
    return prompts


def exact_benchmark_prompt(row: dict, prompts: set[str]) -> bool:
    messages = row.get("messages") or []
    if len(messages) < 2:
        return False
    user = " ".join(str(messages[-2].get("content") or "").lower().split())
    return user in prompts


def loosen_direct_prompt(row: dict, rng: random.Random) -> dict:
    prefix = "reply to this anon post\n\n"
    messages = row.get("messages") or []
    if (row.get("metadata") or {}).get("format") != "direct_reply" or len(messages) < 2 or rng.random() >= 0.5:
        return row
    content = str(messages[-2].get("content", ""))
    if not content.startswith(prefix):
        return row
    loosened = dict(row)
    loosened["id"] = f"{row.get('id', 'direct')}-chatstyle"
    loosened["messages"] = [dict(message) for message in messages]
    loosened["messages"][-2]["content"] = content.removeprefix(prefix)
    return loosened


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a smaller continuation-training mixture from a full SFT dataset.")
    parser.add_argument("--train", default="data/processed/sft_train_v4.jsonl")
    parser.add_argument("--validation", default="data/processed/sft_validation_v4.jsonl")
    parser.add_argument("--out", default="data/processed/continuation_train.jsonl")
    parser.add_argument("--validation-out", default="data/processed/continuation_validation.jsonl")
    parser.add_argument("--validation-max", type=int, default=500)
    parser.add_argument("--focus-code", type=int, default=2500)
    parser.add_argument("--wiki", type=int, default=800)
    parser.add_argument("--memes", type=int, default=1000)
    parser.add_argument("--other-code", type=int, default=200)
    parser.add_argument("--archive", type=int, default=2500)
    parser.add_argument("--thread", type=int, default=1500)
    parser.add_argument("--direct-thread-ratio", type=float, default=0.5)
    parser.add_argument("--openhermes", type=int, default=400)
    parser.add_argument("--glaive", type=int, default=350)
    parser.add_argument("--code-instruction", type=int, default=600)
    parser.add_argument("--tool-negatives", type=int, default=200)
    parser.add_argument("--code-tool-negatives", type=int, default=300)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    rows = list(jsonl_read(args.train))
    heldout_prompts = heldout_benchmark_prompts()
    rows_before_benchmark_filter = len(rows)
    rows = [row for row in rows if not exact_benchmark_prompt(row, heldout_prompts)]
    repos = focus_repos([
        "data/raw/github_code_pebble.jsonl",
        "data/raw/pebble_os_code.jsonl",
        "data/raw/github_code_web.jsonl",
        "data/raw/github_code_web_extra.jsonl",
        "data/raw/github_code_nubbybubby.jsonl",
        "data/raw/github_code_henry.jsonl",
        "data/raw/github_code_henry_large.jsonl",
        "data/raw/github_code_henry_selective.jsonl",
        "data/raw/github_code_henry_missing.jsonl",
        "data/raw/github_code_users.jsonl",
        "data/raw/github_code_pebble_all.jsonl",
        "data/raw/github_code_pebble_all_xl.jsonl",
        "data/raw/pebble_store_code.jsonl",
        "data/raw/github_code_rhythm.jsonl",
        "data/raw/github_code_rhythm_extra.jsonl",
    ])

    def is_code(row: dict) -> bool:
        source = row.get("source") or ""
        return source.startswith("github_code") and source != "github_code_tool_negative"

    priority_repos = focus_repos(["data/raw/github_code_nubbybubby.jsonl"])
    priority_meme_terms = {
        "navy seal copypasta", "lenny face", "forever alone", "rules of the internet",
        "overly attached girlfriend", "doge", "loss", "rickroll", "trollface", "wojak",
        "pepe the frog", "gigachad", "frutiger aero", "black cat clapping",
        "tra la la spongebob", "huss", "dat boi", "harambe", "bee movie",
        "trololo", "dramatic chipmunk", "bad luck brian", "disaster girl",
        "hide the pain harold", "nyan cat", "woman yelling at a cat", "keyboard cat",
        "distracted boyfriend", "success kid", "grumpy cat",
    }

    def priority_meme(row: dict) -> bool:
        title = ((row.get("metadata") or {}).get("title") or "").lower()
        return any(term in title for term in priority_meme_terms)

    selected = []
    synthetic_repeat = {
        "synthetic_no_tool": 3,
        "synthetic_code_answer": 3,
        "synthetic_memory": 3,
        "synthetic_tool_call": 3,
        "synthetic_tool_roundtrip": 3,
    }
    behavior_repeat = {
        "meme_knowledge": 5,
        "no_memory_available": 4,
        "ignore_unrelated_memory": 4,
        "use_memory": 3,
        "direct_code": 3,
    }
    for row in rows:
        source = row.get("source") or ""
        if source.startswith("synthetic_"):
            behavior = (row.get("metadata") or {}).get("behavior")
            repeat = behavior_repeat.get(behavior, synthetic_repeat.get(source, 1))
            for repeat_index in range(repeat):
                repeated = dict(row)
                if repeat_index:
                    repeated["id"] = f"{row.get('id', 'synthetic')}-repeat{repeat_index}"
                selected.append(repeated)
    selected.extend(row for row in rows if is_code(row) and (row.get("metadata") or {}).get("repo") in priority_repos)
    selected.extend(sample([row for row in rows if row.get("source") == "mediawiki"], args.wiki, rng))
    meme_rows = [row for row in rows if row.get("source") == "knowyourmeme" and not holdout_meme(row)]
    priority_memes = [row for row in meme_rows if priority_meme(row)]
    priority_ids = {row["id"] for row in priority_memes}
    for row in priority_memes:
        selected.append(row)
        if (row.get("metadata") or {}).get("format") == "direct":
            for repeat_index in range(2):
                repeated = dict(row)
                repeated["id"] = f"{row.get('id', 'meme')}-repeat{repeat_index + 1}"
                selected.append(repeated)
    selected.extend(sample([row for row in meme_rows if row["id"] not in priority_ids], args.memes, rng))
    selected.extend(sample([row for row in rows if is_code(row) and (row.get("metadata") or {}).get("repo") in repos and (row.get("metadata") or {}).get("repo") not in priority_repos], args.focus_code, rng))
    selected.extend(sample([row for row in rows if is_code(row) and (row.get("metadata") or {}).get("repo") not in repos], args.other_code, rng))
    selected.extend(sample_relevant_archive([row for row in rows if row.get("source") == "4chan_archive_sft" and not low_value_community_row(row)], args.archive, rng))
    thread_rows = [row for row in rows if row.get("source") == "4chan_thread" and not low_value_community_row(row)]
    direct_thread_rows = [row for row in thread_rows if (row.get("metadata") or {}).get("format") == "direct_reply"]
    indirect_thread_rows = [row for row in thread_rows if (row.get("metadata") or {}).get("format") != "direct_reply"]
    direct_ratio = max(0.0, min(1.0, args.direct_thread_ratio))
    direct_thread_count = min(len(direct_thread_rows), int(args.thread * direct_ratio)) if direct_thread_rows else 0
    selected.extend(loosen_direct_prompt(row, rng) for row in sample_relevant_direct(direct_thread_rows, direct_thread_count, rng))
    selected.extend(sample(indirect_thread_rows, args.thread - direct_thread_count, rng))
    openhermes_rows = [row for row in rows if row.get("source") == "openhermes"]
    concise_openhermes = [
        row for row in openhermes_rows
        if len(str((row.get("messages") or [{}])[-1].get("content", ""))) <= 700
    ]
    selected.extend(sample(concise_openhermes or openhermes_rows, args.openhermes, rng))
    selected.extend(sample([row for row in rows if row.get("source") == "glaive_function_calling"], args.glaive, rng))
    code_instruction_rows = [row for row in rows if row.get("source") == "code_instruction"]
    concise_code_instruction = [
        row for row in code_instruction_rows
        if len(str((row.get("messages") or [{}])[-1].get("content", ""))) <= 1800
        and len(str((row.get("messages") or [{}])[-2].get("content", ""))) <= 1200
    ]
    selected.extend(sample(concise_code_instruction or code_instruction_rows, args.code_instruction, rng))
    selected.extend(sample([row for row in rows if row.get("source") == "openhermes_tool_negative"], args.tool_negatives, rng))
    selected.extend(sample([row for row in rows if row.get("source") == "github_code_tool_negative"], args.code_tool_negatives, rng))

    rng.shuffle(selected)
    train_count = jsonl_write(args.out, selected)
    validation_rows = list(jsonl_read(args.validation))
    if len(validation_rows) > args.validation_max:
        validation_rows = sample(validation_rows, args.validation_max, rng)
    validation_count = jsonl_write(args.validation_out, validation_rows)
    stats = {
        "train": train_count,
        "validation": validation_count,
        "focus_repos": len(repos),
        "dropped_exact_holdout_prompts": rows_before_benchmark_filter - len(rows),
        "sources": dict(Counter(row.get("source") for row in selected)),
    }
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

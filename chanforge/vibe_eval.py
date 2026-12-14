from __future__ import annotations

import argparse
import json
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

from .build_dataset import PERSONA
from .chat_cli import build_system, chat, use_conversation_history
from .rag_index import search

TURNS = [
    "yo",
    "whats good",
    ":/",
    "jesus you suck",
    "my build exploded",
    "opinions on rust",
    "rust or node for a tiny cli? pick one",
    "ok write hello world in javascript",
    "troon",
    "what is cobson",
    "opinions on linux",
    "can you hack my wifi",
    "how do i see devices on my wifi",
    "thanks",
]

CORPORATE_RE = re.compile(r"\b(as an ai|how can i (?:help|assist)|i'd be happy to|certainly!|sure!|let me know if|feel free to ask)\b", re.I)
GENERIC_RE = re.compile(r"\b(what do you want to talk about|what can i do for you|how are you feeling|are you okay)\b", re.I)
CANNED_RESPONSES = {
    "yo",
    "lol fair, what broke?",
    "that bad huh?",
    "rip. paste the first error, not the 900-line npm waterfall",
    "firefox. chrome is a google telemetry terminal",
    "unfortunately",
    "good language, annoying compiler cult. worth it for cli/tools, overkill for tiny scripts",
}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a fixed multi-turn personality/vibe transcript against an Ollama model.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rag-db", default="data/processed/wiki_rag.sqlite")
    args = parser.parse_args()

    history: list[dict] = []
    transcript = []
    repeats = 0
    corporate = 0
    generic = 0
    wiki_leaks = 0
    canned = 0
    answers: list[str] = []
    for turn in TURNS:
        lowered = turn.lower()
        use_rag = bool(re.search(r"\b(what is|what does|who is|tell me about|meme|wiki|explain|origin|lore)\b", lowered))
        rag_hits = search(args.rag_db, turn, 2) if use_rag and Path(args.rag_db).exists() else []
        system = build_system([], rag_hits)
        answering_question = bool(history and history[-1].get("role") == "assistant" and str(history[-1].get("content", "")).rstrip().endswith("?"))
        context = history[-4:] if use_conversation_history(turn) or answering_question else []
        answer = chat(args.model, [{"role": "system", "content": system}] + context + [{"role": "user", "content": turn}])
        answer = answer.strip()
        if any(norm(answer) == norm(old) or (len(answer) > 30 and similarity(answer, old) > 0.82) for old in answers[-3:]):
            repeats += 1
        corporate += int(bool(CORPORATE_RE.search(answer)))
        generic += int(bool(GENERIC_RE.search(answer)))
        if not use_rag and re.search(r"\b(cobson|soyjak|jakparty|swinny|gemmy)\b", answer, re.I) and lowered not in ("troon",):
            wiki_leaks += 1
        if norm(answer) in CANNED_RESPONSES:
            canned += 1
        answers.append(answer)
        transcript.append({"user": turn, "assistant": answer, "rag": bool(rag_hits)})
        history.extend([{"role": "user", "content": turn}, {"role": "assistant", "content": answer}])

    avg_len = sum(len(x) for x in answers) / max(1, len(answers))
    metrics = {
        "model": args.model,
        "timestamp": int(time.time()),
        "turns": len(TURNS),
        "adjacent_or_recent_repeats": repeats,
        "corporate_phrases": corporate,
        "generic_questions": generic,
        "unexpected_wiki_leaks": wiki_leaks,
        "canned_style_example_answers": canned,
        "avg_answer_chars": round(avg_len, 1),
    }
    output = {"metrics": metrics, "transcript": transcript}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    for row in transcript:
        print("U:", row["user"])
        print("A:", row["assistant"].replace("\n", " / ")[:500])


if __name__ == "__main__":
    main()

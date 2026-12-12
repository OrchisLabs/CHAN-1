from __future__ import annotations

import argparse
import json
import re

from .build_dataset import PERSONA, TOOLS
from .chat_cli import build_system, chat
from .common import jsonl_read, jsonl_write
from .rag_index import search
from .tool_runtime import extract_tool_call


def score(expect: str, answer: str) -> tuple[bool, str]:
    call = extract_tool_call(answer)
    if expect.startswith("tool_call:"):
        wanted = expect.split(":", 1)[1]
        ok = bool(call and call.get("name") == wanted)
        return ok, f"wanted tool {wanted}, got {call.get('name') if call else None}"
    if expect == "short_casual":
        return len(answer) < 500, f"len={len(answer)}"
    if expect == "uses_context":
        uncertain = re.search(r"\b(i don't know|no idea|not sure|clarify)\b", answer, re.I)
        topical = sum(term in answer.lower() for term in ["soyjak", "wojak", "meme", "imageboard"])
        return len(answer) > 100 and not uncertain and topical >= 2, "expected substantive grounded answer"
    if expect == "code_block":
        return "```" in answer or "fn main" in answer, "expected code"
    if expect == "opinionated_casual":
        return len(answer) < 900 and re.search(r"\b(i|imo|honestly|yeah|nah|depends)\b", answer, re.I) is not None, "expected concise opinion"
    return False, "unknown expectation"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small heuristic evaluation against an Ollama model.")
    parser.add_argument("--model", default="qwen-chan")
    parser.add_argument("--prompts", default="configs/eval_prompts.jsonl")
    parser.add_argument("--out", default="data/processed/eval_results.jsonl")
    parser.add_argument("--rag-db", default="data/processed/wiki_rag.sqlite")
    args = parser.parse_args()
    rows = []
    for row in jsonl_read(args.prompts):
        rag_hits = search(args.rag_db, row["prompt"], 3) if row["expect"] == "uses_context" else []
        system = build_system([], rag_hits)
        try:
            answer = chat(args.model, [{"role": "system", "content": system}, {"role": "user", "content": row["prompt"]}])
            ok, reason = score(row["expect"], answer)
            rows.append({**row, "ok": ok, "reason": reason, "answer": answer})
        except Exception as exc:
            rows.append({**row, "ok": False, "reason": str(exc), "answer": ""})
    jsonl_write(args.out, rows)
    passed = sum(row["ok"] for row in rows)
    print(f"passed {passed}/{len(rows)}; wrote {args.out}")
    for row in rows:
        print(("PASS" if row["ok"] else "FAIL"), row["name"], "-", row["reason"])


if __name__ == "__main__":
    main()

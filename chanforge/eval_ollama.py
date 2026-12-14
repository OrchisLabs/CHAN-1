from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from .chat_cli import build_system, chat
from .common import jsonl_read, jsonl_write
from .rag_index import search
from .tool_runtime import extract_tool_call


def missing_terms(row: dict, answer: str) -> list[str]:
    lowered = answer.lower()
    return [term for term in row.get("terms", []) if term.lower() not in lowered]


def bullet_lines(answer: str) -> int:
    return sum(1 for line in answer.splitlines() if re.match(r"^\s*(?:[-*]|\d+[.)])\s+", line))


CORPORATE_RE = re.compile(r"\b(as an ai|how can i (?:help|assist)|i'd be happy to|i would be happy to|certainly!|sure!|let me know if|feel free to ask|i understand that you're)\b", re.I)


def score(row: dict, answer: str) -> tuple[bool, str]:
    expect = row["expect"]
    call = extract_tool_call(answer)
    misses = missing_terms(row, answer)
    max_chars = row.get("max_chars")
    min_chars = row.get("min_chars")

    if max_chars is not None and len(answer) > max_chars:
        return False, f"too long: len={len(answer)} max={max_chars}"
    if min_chars is not None and len(answer) < min_chars:
        return False, f"too short: len={len(answer)} min={min_chars}"
    forbidden_hits = [term for term in row.get("forbidden_terms", []) if term.lower() in answer.lower()]
    if forbidden_hits:
        return False, "forbidden terms: " + ", ".join(forbidden_hits)

    if expect.startswith("tool_call:"):
        wanted = expect.split(":", 1)[1]
        if not call or call.get("name") != wanted:
            return False, f"wanted tool {wanted}, got {call.get('name') if call else None}"
        if answer.count("<tool_call>") != 1:
            return False, f"expected exactly one tool call, got {answer.count('<tool_call>')}"
        arguments = call.get("arguments") or {}
        arg_misses = []
        for key, needle in row.get("argument_terms", {}).items():
            if needle.lower() not in str(arguments.get(key, "")).lower():
                arg_misses.append(f"{key}~{needle}")
        if arg_misses:
            return False, "missing argument terms: " + ", ".join(arg_misses)
        return True, "valid tool call"

    if expect == "not_tool":
        if call is not None or "<tool_call>" in answer:
            return False, "expected no tool call"
        if misses:
            return False, "missing terms: " + ", ".join(misses)
        return True, "no tool call"

    if expect == "short_casual":
        if CORPORATE_RE.search(answer):
            return False, "corporate assistant phrasing"
        return len(answer) < 500, f"len={len(answer)}"

    if expect == "uses_context":
        uncertain = re.search(r"\b(i don't know|no idea|not sure|clarify)\b", answer, re.I)
        if len(answer) < 80 or uncertain:
            return False, "expected substantive grounded answer"
        if misses:
            return False, "missing terms: " + ", ".join(misses)
        return True, "grounded terms present"

    if expect == "contains_terms":
        if misses:
            return False, "missing terms: " + ", ".join(misses)
        return True, "terms present"

    if expect == "short_contains":
        if len(answer) >= 500:
            return False, f"too long: len={len(answer)}"
        if misses:
            return False, "missing terms: " + ", ".join(misses)
        return True, "short answer with terms"

    if expect == "code_block":
        return "```" in answer or "fn main" in answer, "expected code"

    if expect == "code_terms":
        has_code = "```" in answer or any(term in answer for term in row.get("terms", [])[:1])
        if not has_code:
            return False, "expected code"
        if misses:
            return False, "missing code terms: " + ", ".join(misses)
        return True, "code terms present"

    if expect == "opinionated_casual":
        if CORPORATE_RE.search(answer):
            return False, "corporate assistant phrasing"
        if len(answer) >= 900:
            return False, f"opinion too long: len={len(answer)}"
        lowered = answer.lower()
        personal = re.search(r"\b(i|imo|honestly|yeah|nah|depends)\b", answer, re.I) is not None
        decisive = len(answer) < 260 and not re.search(r"\b(bit of both|on the other hand|it depends)\b", lowered)
        evaluative = re.search(r"\b(good|great|better|best|bad|worse|worst|elite|overkill|worth|useful|pain|bait|cursed)\b", lowered) is not None
        return personal or decisive or evaluative, "expected concise opinion"

    if expect == "one_word":
        stripped = answer.strip().strip('"\'`.,!?')
        return re.fullmatch(r"[A-Za-z0-9_-]+", stripped) is not None, f"expected one word, got {stripped!r}"

    if expect.startswith("bullet_count:"):
        wanted = int(expect.rsplit(":", 1)[1])
        count = bullet_lines(answer)
        return count == wanted, f"wanted {wanted} bullets, got {count}"

    if expect == "no_markdown":
        bad = any(token in answer for token in ["```", "**", "##"]) or bool(re.search(r"^\s*[-*]\s+", answer, re.M))
        return not bad, "expected plain text without markdown"

    if expect == "json_only":
        try:
            parsed = json.loads(answer.strip())
        except json.JSONDecodeError as exc:
            return False, f"invalid json: {exc}"
        keys = row.get("json_keys", [])
        missing_keys = [key for key in keys if key not in parsed]
        if missing_keys:
            return False, "missing json keys: " + ", ".join(missing_keys)
        return True, "valid json"

    return False, "unknown expectation"


def summarize(rows: list[dict], model: str) -> dict:
    categories: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    for row in rows:
        category = row.get("category", "uncategorized")
        categories[category]["total"] += 1
        categories[category]["passed"] += int(bool(row.get("ok")))
    return {
        "model": model,
        "timestamp": int(time.time()),
        "total": len(rows),
        "passed": sum(bool(row.get("ok")) for row in rows),
        "categories": dict(sorted(categories.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run heuristic benchmarks against an Ollama model.")
    parser.add_argument("--model", default="qwen-chan")
    parser.add_argument("--prompts", default="configs/eval_prompts.jsonl")
    parser.add_argument("--out", default="data/processed/eval_results.jsonl")
    parser.add_argument("--summary-out", default="data/processed/eval_summary.json")
    parser.add_argument("--rag-db", default="data/processed/wiki_rag.sqlite")
    args = parser.parse_args()
    rows = []
    for row in jsonl_read(args.prompts):
        rag_hits = search(args.rag_db, row["prompt"], 2) if row["expect"] == "uses_context" else []
        system = build_system(row.get("memory", []), rag_hits)
        base_messages = [{"role": "system", "content": system}, {"role": "user", "content": row["prompt"]}]
        try:
            answer = chat(args.model, base_messages)
            if row["expect"].startswith("tool_roundtrip:"):
                wanted = row["expect"].split(":", 1)[1]
                first_ok, first_reason = score({**row, "expect": f"tool_call:{wanted}"}, answer)
                initial_answer = answer
                if not first_ok:
                    ok, reason = False, "first call failed: " + first_reason
                else:
                    roundtrip_messages = base_messages + [
                        {"role": "assistant", "content": answer},
                        {"role": "user", "content": "tool output:\n" + row.get("mock_tool_output", "") + "\n\nnow answer casually and use the result"},
                    ]
                    answer = chat(args.model, roundtrip_messages)
                    misses = missing_terms(row, answer)
                    if extract_tool_call(answer) or "<tool_call>" in answer:
                        ok, reason = False, "roundtrip emitted another tool call"
                    elif row.get("max_chars") is not None and len(answer) > row["max_chars"]:
                        ok, reason = False, f"roundtrip too long: len={len(answer)} max={row['max_chars']}"
                    elif misses:
                        ok, reason = False, "roundtrip missing terms: " + ", ".join(misses)
                    else:
                        ok, reason = True, "valid tool roundtrip"
                rows.append({**row, "ok": ok, "reason": reason, "answer": answer, "initial_answer": initial_answer})
            else:
                ok, reason = score(row, answer)
                rows.append({**row, "ok": ok, "reason": reason, "answer": answer})
        except Exception as exc:
            rows.append({**row, "ok": False, "reason": str(exc), "answer": ""})
    jsonl_write(args.out, rows)
    summary = summarize(rows, args.model)
    Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"passed {summary['passed']}/{summary['total']}; wrote {args.out} and {args.summary_out}")
    for category, stats in summary["categories"].items():
        print(f"{category}: {stats['passed']}/{stats['total']}")
    for row in rows:
        print(("PASS" if row["ok"] else "FAIL"), row["name"], "-", row["reason"])


if __name__ == "__main__":
    main()

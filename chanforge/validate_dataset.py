from __future__ import annotations

import argparse
import collections
import json
import re

from .build_dataset import severe_abuse
from .common import jsonl_read
from .tool_runtime import extract_tool_call


def validate(path: str) -> dict:
    counts = collections.Counter()
    errors = collections.Counter()
    unsafe = 0
    duplicate_ids = 0
    seen = set()
    total_chars = 0
    tool_calls = 0
    tool_parse_failures = 0
    rows = 0
    for row in jsonl_read(path):
        rows += 1
        counts[row.get("source", "unknown")] += 1
        row_id = row.get("id")
        if row_id in seen:
            duplicate_ids += 1
        seen.add(row_id)
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            errors["missing_messages"] += 1
            continue
        if messages[-1].get("role") != "assistant":
            errors["last_not_assistant"] += 1
        text = "\n".join(str(m.get("content", "")) for m in messages)
        total_chars += len(text)
        if severe_abuse(text):
            unsafe += 1
        assistant = messages[-1].get("content", "")
        if "<tool_call>" in assistant:
            tool_calls += 1
            if not extract_tool_call(assistant):
                tool_parse_failures += 1
    return {
        "rows": rows,
        "sources": dict(counts),
        "errors": dict(errors),
        "duplicate_ids": duplicate_ids,
        "unsafe_examples": unsafe,
        "assistant_tool_calls": tool_calls,
        "tool_parse_failures": tool_parse_failures,
        "avg_chars": round(total_chars / max(1, rows), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate normalized SFT JSONL structure, mixture, tool-call syntax, and basic safety filters.")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    print(json.dumps({path: validate(path) for path in args.paths}, indent=2))


if __name__ == "__main__":
    main()

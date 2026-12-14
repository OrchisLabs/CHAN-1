from __future__ import annotations

import argparse
import ast
import json
import re
from typing import Iterable

from .common import jsonl_write, stable_id

TURN_RE = re.compile(r"(?:^|\n\n\n)(USER|ASSISTANT|FUNCTION RESPONSE): ")
FUNCTION_RE = re.compile(r"<functioncall>\s*(\{.*?\})\s*(?:<\|endoftext\|>)?", re.S)
END_RE = re.compile(r"\s*<\|endoftext\|>\s*")


def normalize_function_calls(text: str) -> str:
    decoder = json.JSONDecoder()
    output = []
    cursor = 0
    while True:
        start = text.find("<functioncall>", cursor)
        if start == -1:
            output.append(text[cursor:])
            break
        json_start = start + len("<functioncall>")
        while json_start < len(text) and text[json_start].isspace():
            json_start += 1
        try:
            end_marker = text.find("<|endoftext|>", json_start)
            raw_call = text[json_start:end_marker].strip() if end_marker != -1 else text[json_start:].strip()
            used = None
            if raw_call:
                try:
                    call = json.loads(raw_call)
                except json.JSONDecodeError:
                    call = ast.literal_eval(raw_call)
                used = (end_marker - json_start) if end_marker != -1 else len(raw_call)
            else:
                call, used = decoder.raw_decode(text[json_start:])
            args = call.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    try:
                        args = ast.literal_eval(args)
                    except (ValueError, SyntaxError):
                        args = {"input": args}
            call["arguments"] = args
            replacement = "<tool_call>" + json.dumps(call, ensure_ascii=False) + "</tool_call>"
            output.append(text[cursor:start])
            output.append(replacement)
            cursor = json_start + used
        except Exception:
            output.append(text[cursor : start + len("<functioncall>")])
            cursor = start + len("<functioncall>")
    return "".join(output)


def weak_exact_echo(messages: list[dict]) -> bool:
    if not messages or messages[-1].get("role") != "assistant":
        return True
    final = (messages[-1].get("content") or "").strip()
    if len(final) < 2 or not any(ch.isalpha() for ch in final):
        return True
    if final.startswith(("http://", "https://")) and len(final) < 160:
        return True
    previous_user = next((turn.get("content") or "" for turn in reversed(messages[:-1]) if turn.get("role") == "user"), "")
    return bool(previous_user.strip() and final == previous_user.strip())


def convert_openhermes(row: dict) -> dict | None:
    messages = []
    system_prompt = row.get("system_prompt") or row.get("custom_instruction")
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    for turn in row.get("conversations") or []:
        role = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}.get(turn.get("from"))
        value = turn.get("value")
        if role and value and not (role == "system" and system_prompt):
            messages.append({"role": role, "content": value})
    if len(messages) < 2 or weak_exact_echo(messages):
        return None
    return {"id": stable_id("openhermes", row.get("id"), messages[-1]["content"]), "source": "openhermes", "messages": messages, "metadata": {"dataset": "teknium/OpenHermes-2.5"}}


def parse_glaive_chat(chat: str) -> list[dict]:
    matches = list(TURN_RE.finditer(chat))
    messages = []
    for index, match in enumerate(matches):
        role = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(chat)
        content = END_RE.sub("", chat[start:end].strip())
        if not content:
            continue
        if role == "USER":
            messages.append({"role": "user", "content": content})
        elif role == "FUNCTION RESPONSE":
            messages.append({"role": "user", "content": "tool output:\n" + content + "\n\nnow answer using the result"})
        else:
            content = normalize_function_calls(content)
            messages.append({"role": "assistant", "content": content})
    return messages


def convert_glaive(row: dict) -> dict | None:
    system = (row.get("system") or "").removeprefix("SYSTEM:").strip()
    messages = parse_glaive_chat(row.get("chat") or "")
    if system:
        messages.insert(0, {"role": "system", "content": system})
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        return None
    return {"id": stable_id("glaive", row.get("chat")), "source": "glaive_function_calling", "messages": messages, "metadata": {"dataset": "glaiveai/glaive-function-calling-v2"}}


def expand_tool_call_examples(row: dict) -> Iterable[dict]:
    messages = row.get("messages") or []
    for index, turn in enumerate(messages):
        if turn.get("role") != "assistant" or "<tool_call>" not in (turn.get("content") or ""):
            continue
        prefix = messages[: index + 1]
        if len(prefix) < 2:
            continue
        yield {
            **row,
            "id": stable_id(row.get("id"), "tool_turn", index),
            "messages": [dict(item) for item in prefix],
            "metadata": {**row.get("metadata", {}), "tool_turn": index},
        }


def convert_row(row: dict, schema: str) -> dict | None:
    if schema == "openhermes":
        return convert_openhermes(row)
    if schema == "glaive":
        return convert_glaive(row)
    if row.get("messages"):
        return {"id": stable_id("hf", json.dumps(row, sort_keys=True)[:1000]), "source": "hf_messages", "messages": row["messages"], "metadata": {}}
    if row.get("conversations"):
        return convert_openhermes(row)
    if row.get("chat"):
        return convert_glaive(row)
    if row.get("instruction") and row.get("output"):
        messages = []
        if row.get("input"):
            user = row["instruction"] + "\n\n" + row["input"]
        else:
            user = row["instruction"]
        messages.extend([{"role": "user", "content": user}, {"role": "assistant", "content": row["output"]}])
        return {"id": stable_id("hf_alpaca", user, row["output"]), "source": "hf_instruction", "messages": messages, "metadata": {}}
    if row.get("query") and row.get("answer"):
        user = str(row["query"])
        answer = str(row["answer"])
        messages = [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
        return {"id": stable_id("hf_query", user, answer), "source": "hf_instruction", "messages": messages, "metadata": {"lang": row.get("lang"), "resource": row.get("resource")}}
    return None


def stream_rows(dataset: str, split: str, schema: str, max_rows: int | None) -> Iterable[dict]:
    from datasets import load_dataset

    stream = load_dataset(dataset, split=split, streaming=True)
    count = 0
    for row in stream:
        converted = convert_row(row, schema)
        if converted:
            converted["metadata"]["source_dataset"] = dataset
            if dataset == "AiAF/4chan-boards-sft-datasets":
                converted["source"] = "4chan_archive_sft"
            elif dataset in {"sahil2801/CodeAlpaca-20k", "m-a-p/CodeFeedback-Filtered-Instruction", "theblackcat102/evol-codealpaca-v1"}:
                converted["source"] = "code_instruction"
            yield converted
            count += 1
            if max_rows is not None and count >= max_rows:
                return
            if converted.get("source") == "glaive_function_calling":
                for output in expand_tool_call_examples(converted):
                    yield output
                    count += 1
                    if max_rows is not None and count >= max_rows:
                        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert public Hugging Face SFT datasets into chanforge messages JSONL.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--schema", choices=["auto", "openhermes", "glaive"], default="auto")
    parser.add_argument("--max-rows", type=int, default=10000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    count = jsonl_write(args.out, stream_rows(args.dataset, args.split, args.schema, args.max_rows))
    print(f"wrote {count} examples to {args.out}")


if __name__ == "__main__":
    main()

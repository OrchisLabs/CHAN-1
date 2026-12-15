from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

from .build_dataset import PERSONA, RAG_INSTRUCTION, TOOLS
from .rag_index import search
from .tool_runtime import execute_tool, extract_tool_call

CHAT_STYLE_GUIDE = """
Style examples:
user: yo
assistant: yo
user: jesus you suck
assistant: lol fair, what broke?
user: :/
assistant: that bad huh?
user: u alive
assistant: unfortunately
Style examples show tone only. Do not introduce a new technical topic unless the user asks about it.
"""

EXAMPLE_TOPIC_RE = re.compile(r"\b(rust|firefox|chrome|npm|node\.js|node|browser)\b", re.I)


def load_memory(path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text())
    except Exception:
        return []


def save_memory(path: Path, memory: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(memory[-100:], indent=2), encoding="utf-8")


def chat(model: str, messages: list[dict], temperature: float = 0.68) -> str:
    options = {
        "temperature": temperature,
        "repeat_penalty": 1.06,
        "presence_penalty": 0.1,
        "frequency_penalty": 0.1,
        "num_predict": 300,
    }
    payload = json.dumps({"model": model, "messages": messages, "stream": False, "options": options}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        data = json.loads(response.read().decode())
    return (data.get("message") or {}).get("content", "")


def infer_memory(user: str) -> str | None:
    text = user.strip()
    remember = re.search(r"^remember(?: that)?[:,]?\s+(.+)$", text, re.I)
    if remember:
        value = remember.group(1).strip().rstrip(".!")
        return infer_memory(value) or (value if 3 <= len(value) <= 180 else None)
    favorite = re.search(r"^my (?:favorite|fav)\s+([\w -]+?)\s+is\s+(.+)$", text, re.I)
    if favorite:
        category = favorite.group(1).strip().rstrip(".!")
        value = favorite.group(2).strip().rstrip(".!")
        if 2 <= len(category) <= 40 and 1 <= len(value) <= 120:
            return f"user's favorite {category} is {value}"
    favorite = re.search(r"^my favorite ([\w -]+?) is\s+(.+)$", text, re.I)
    if favorite:
        kind = favorite.group(1).strip().rstrip(".!")
        value = favorite.group(2).strip().rstrip(".!")
        if 2 <= len(kind) <= 40 and 1 <= len(value) <= 120:
            return f"user's favorite {kind} is {value}"
    named = re.search(r"^my ([\w -]+?)(?:'s|’s) name is\s+(.+)$", text, re.I)
    if named:
        relation = named.group(1).strip().rstrip(".!")
        value = named.group(2).strip().rstrip(".!")
        if 2 <= len(relation) <= 40 and 1 <= len(value) <= 120:
            return f"user's {relation}'s name is {value}"
    fact_handlers = [
        (r"^i live in\s+(.+)$", "user lives in "),
        (r"^i work at\s+(.+)$", "user works at "),
        (r"^i work on\s+(.+)$", "user works on "),
        (r"^my timezone is\s+(.+)$", "user's timezone is "),
        (r"^my birthday is\s+(.+)$", "user's birthday is "),
    ]
    for pattern, prefix in fact_handlers:
        match = re.search(pattern, text, re.I)
        if match:
            value = match.group(1).strip().rstrip(".!")
            if 2 <= len(value) <= 120:
                return prefix + value
    handlers = [
        (r"^my name is\s+(.+)$", "user's name is "),
        (r"^i\s+(?:really\s+)?(?:like|love)\s+(.+)$", "user likes "),
        (r"^i(?:\s+really\s+am|\s+am|'m|m)\s+into\s+(.+)$", "user likes "),
        (r"^i\s+(?:really\s+)?hate\s+(.+)$", "user dislikes "),
        (r"^i prefer\s+(.+)$", "user prefers "),
        (r"^i use\s+(.+)$", "user uses "),
        (r"^i(?:'m|m| am)\s+(?:currently\s+)?working on\s+(.+)$", "user is working on "),
    ]
    for pattern, prefix in handlers:
        match = re.search(pattern, text, re.I)
        if match:
            value = match.group(1).strip().rstrip(".!")
            if 3 <= len(value) <= 180:
                return prefix + value
    return None


def memory_key(fact: str) -> str | None:
    for prefix in ("user lives in ", "user works at ", "user works on "):
        if fact.startswith(prefix):
            return prefix.rstrip()
    if fact.startswith("user's ") and " is " in fact:
        return fact.rsplit(" is ", 1)[0]
    return None


def upsert_memory(memory: list[str], fact: str) -> None:
    key = memory_key(fact)
    if key:
        for index, old in enumerate(memory):
            if memory_key(old) == key:
                memory[index] = fact
                return
    memory.append(fact)


def should_retrieve(user: str) -> bool:
    lowered = user.lower().strip()
    if re.fullmatch(r"(hi+|hello|hey+|yo+|sup|whats up|what's up|lol+|lmao+|thanks|thank you|thx|ok|okay|cool|nice|true|good morning|good night|gn|gm)[!.\s]*", lowered):
        return False
    if re.search(r"\b(remember|my name|my favorite|about me|what am i|what do i like|what do you know about me)\b", lowered):
        return False
    if infer_memory(user):
        return False
    if re.search(r"\b(write|code|debug|fix|compile|implement|function|script|typescript|tsx|javascript|html|css|rust|swift|pebble c)\b", lowered):
        return False
    knowledge_intent = re.search(r"\b(wiki|meme|mean|meaning|what is|what does|who is|who was|explain|rundown|tell me about|define|origin|lore)\b", lowered)
    opinion_chat = re.search(r"\b(opinion|opinions|think|thoughts|rate|feel about|like or hate)\b", lowered)
    if opinion_chat and not re.search(r"\b(meme|wiki)\b", lowered):
        return False
    if re.search(r"\b(i|im|i'm|me|my|you|your|we|ur)\b", lowered) and not re.search(r"\b(tell me about|what is|what does|who is|who was|meme|wiki)\b", lowered):
        return False
    return bool(knowledge_intent)


def example_topic_leak(answer: str, user: str, context: list[dict]) -> bool:
    answer_hit = EXAMPLE_TOPIC_RE.search(answer)
    if not answer_hit:
        return False
    user_text = "\n".join([user] + [str(message.get("content", "")) for message in context if message.get("role") == "user"])
    return not EXAMPLE_TOPIC_RE.search(user_text)


def use_conversation_history(user: str) -> bool:
    stripped = user.strip().lower()
    continuity = {
        "yo", "hey", "hi", "hello", "sup", "thanks", "thank you", "thx", "ok", "okay", "yes", "yeah", "no", "nah",
        "lol", "lmao", "true", "based", "cringe", "why", "how", "wdym", "what", "huh", "u alive", ":/", ":(", ":)",
    }
    if stripped in continuity:
        return True
    if re.fullmatch(r"[a-z0-9_-]{2,24}", stripped):
        return False
    return True


def build_system(memory: list[str], rag_hits: list[dict]) -> str:
    system = PERSONA + "\n" + CHAT_STYLE_GUIDE + "\nAvailable tools:\n" + json.dumps(TOOLS, indent=2)
    if memory:
        system += "\nPersistent user memory:\n" + "\n".join(f"- {x}" for x in memory[-30:])
    if rag_hits:
        context = "\n\n".join(f"[{hit['title']}]\n{hit['text'][:1000]}" for hit in rag_hits)
        system += "\n" + RAG_INSTRUCTION + context
    return system


def main() -> None:
    parser = argparse.ArgumentParser(description="Ollama CLI wrapper with memory, wiki RAG, and confirmed local tool execution.")
    parser.add_argument("--model", default="qwen-chan")
    parser.add_argument("--memory-file", default="data/memory.json")
    parser.add_argument("--rag-db", default="data/processed/wiki_rag.sqlite")
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--no-rag", action="store_true")
    parser.add_argument("--auto-tools", action="store_true", help="Execute requested tools without an interactive confirmation prompt.")
    args = parser.parse_args()

    memory_path = Path(args.memory_file)
    memory = load_memory(memory_path)
    history: list[dict] = []
    rag_db = args.rag_db if Path(args.rag_db).exists() and not args.no_rag else None
    print("CHAN-1 cli — /remember <fact>, /memory, /exit")
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in {"/exit", "/quit"}:
            break
        if user.startswith("/remember "):
            upsert_memory(memory, user.removeprefix("/remember ").strip())
            save_memory(memory_path, memory)
            print("remembered")
            continue
        if user == "/memory":
            print("\n".join(f"- {x}" for x in memory) or "no memories")
            continue

        inferred = infer_memory(user)
        if inferred and inferred not in memory:
            upsert_memory(memory, inferred)
            save_memory(memory_path, memory)

        rag_hits = search(rag_db, user, 2) if rag_db and should_retrieve(user) else []
        system = build_system(memory, rag_hits)
        answering_question = bool(history and history[-1].get("role") == "assistant" and str(history[-1].get("content", "")).rstrip().endswith("?"))
        context = history[-4:] if use_conversation_history(user) or answering_question else []
        messages = [{"role": "system", "content": system}] + context + [{"role": "user", "content": user}]
        try:
            answer = chat(args.model, messages)
            recent_answers = [" ".join(m.get("content", "").lower().split()) for m in history[-8:] if m.get("role") == "assistant"]
            normalized_answer = " ".join(answer.lower().split())
            answer_words = set(re.findall(r"[\w']+", normalized_answer))

            def too_similar(previous: str) -> bool:
                previous_words = set(re.findall(r"[\w']+", previous))
                return bool(answer_words and previous_words) and len(answer_words & previous_words) / max(1, min(len(answer_words), len(previous_words))) > 0.68

            if len(answer) > 20 and any(normalized_answer == previous or too_similar(previous) for previous in recent_answers):
                answer = chat(args.model, messages, temperature=0.9)
            if example_topic_leak(answer, user, context):
                retry_messages = [dict(messages[0])] + messages[1:]
                retry_messages[0]["content"] += "\nDo not import Rust, browser, npm, or other topics from the style examples unless the user explicitly mentioned them. Answer only the user's current topic."
                retry_answer = chat(args.model, retry_messages, temperature=0.45)
                if retry_answer.strip() and not example_topic_leak(retry_answer, user, context):
                    answer = retry_answer
            call = extract_tool_call(answer)
            if call:
                print(f"tool?> {json.dumps(call, ensure_ascii=False)}")
                approved = args.auto_tools or input("run it? [y/N] ").strip().lower() in {"y", "yes"}
                if approved:
                    try:
                        output = execute_tool(call, args.workspace)
                    except Exception as exc:
                        output = f"error: {exc}"
                    print(f"tool> {output[:2000]}")
                    messages.extend(
                        [
                            {"role": "assistant", "content": answer},
                            {"role": "user", "content": "tool output:\n" + output[:6000] + "\n\nnow answer casually and use the result"},
                        ]
                    )
                    answer = chat(args.model, messages)
                else:
                    answer = "tool call declined"
        except Exception as exc:
            print(f"error: {exc}")
            continue
        print(f"bot> {answer}")
        history.extend([{"role": "user", "content": user}, {"role": "assistant", "content": answer}])


if __name__ == "__main__":
    main()

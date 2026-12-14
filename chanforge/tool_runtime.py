from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

def extract_tool_call(text: str) -> dict | None:
    match = re.search(r"<tool_call>\s*(\{)", text)
    if not match:
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(text[match.start(1) :])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def workspace_path(workspace: Path, value: str) -> Path:
    path = (workspace / value).resolve()
    if workspace.resolve() not in path.parents and path != workspace.resolve():
        raise ValueError("path escapes workspace")
    return path


def execute_tool(call: dict, workspace: str | Path, timeout: int = 30) -> str:
    workspace = Path(workspace).resolve()
    name = call.get("name")
    args = call.get("arguments") or {}
    if name == "run_shell":
        command = args.get("command")
        if not command:
            return "error: missing command"
        result = subprocess.run(command, shell=True, cwd=workspace, capture_output=True, text=True, timeout=timeout)
        output = (result.stdout + result.stderr).strip()
        return f"exit={result.returncode}\n" + (output[:12000] or "no output")
    if name == "read_file":
        path = workspace_path(workspace, args.get("path") or "")
        return path.read_text(encoding="utf-8", errors="replace")[:20000]
    if name == "write_file":
        path = workspace_path(workspace, args.get("path") or "")
        content = args.get("content") or ""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} chars to {path.relative_to(workspace)}"
    if name == "search_code":
        pattern = args.get("pattern")
        if not pattern:
            return "error: missing pattern"
        result = subprocess.run(["rg", "-n", "-S", "-m", "80", pattern, "."], cwd=workspace, capture_output=True, text=True, timeout=timeout)
        return (result.stdout or result.stderr or "no matches")[:12000]
    return f"error: unknown tool {name}"

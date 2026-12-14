from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from .build_dataset import PERSONA


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an Ollama Modelfile for a merged safetensors model and optionally run ollama create.")
    parser.add_argument("--model-dir", default="models/qwen-chan-merged")
    parser.add_argument("--name", default="qwen-chan")
    parser.add_argument("--out", default="Modelfile")
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()

    model_dir = Path(args.model_dir).resolve()
    content = f'''FROM {model_dir}
SYSTEM """{PERSONA}"""
PARAMETER temperature 0.65
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.08
PARAMETER num_ctx 4096
PARAMETER num_predict 900
'''
    Path(args.out).write_text(content, encoding="utf-8")
    print(f"wrote {args.out}")
    if args.create:
        local_ollama = Path("deps/ollama/bin/ollama")
        ollama = str(local_ollama) if local_ollama.exists() else "ollama"
        subprocess.run([ollama, "create", args.name, "-f", args.out], check=True)
        print(f"created ollama model {args.name}")


if __name__ == "__main__":
    main()

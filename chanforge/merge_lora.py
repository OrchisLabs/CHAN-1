from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge a QLoRA adapter into its base model for export.")
    parser.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter", default="models/qwen-chan-lora")
    parser.add_argument("--out", default="models/qwen-chan-merged")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    model = PeftModel.from_pretrained(base, args.adapter)
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    tokenizer.save_pretrained(args.out)
    tokenizer_config = Path(args.out) / "tokenizer_config.json"
    if tokenizer_config.exists():
        config = json.loads(tokenizer_config.read_text())
        if isinstance(config.get("extra_special_tokens"), list):
            config.pop("extra_special_tokens", None)
            tokenizer_config.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"saved merged model to {args.out}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def template_token_ids(tokenizer, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    if hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return list(encoded)


def encode_example(tokenizer, example: dict[str, Any], max_seq_len: int) -> dict[str, Any]:
    messages = example["messages"]
    full_ids = template_token_ids(tokenizer, messages, False)
    prefix_ids = template_token_ids(tokenizer, messages[:-1], True)
    full_ids = full_ids[:max_seq_len]
    prefix_len = min(len(prefix_ids), len(full_ids))
    labels = [-100] * prefix_len + full_ids[prefix_len:]
    return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids), "length": len(full_ids)}


@dataclass
class CausalCollator:
    pad_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in features)
        input_ids, labels, attention = [], [], []
        for feature in features:
            pad = max_len - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * pad)
            labels.append(feature["labels"] + [-100] * pad)
            attention.append(feature["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA SFT for small Qwen/Mistral-style chat models.")
    parser.add_argument("--model", default=os.environ.get("BASE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--train", default="data/processed/sft_train.jsonl")
    parser.add_argument("--validation", default="data/processed/sft_validation.jsonl")
    parser.add_argument("--out", default="models/qwen-chan-lora")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--adapter", help="Existing LoRA adapter to continue training instead of starting a fresh adapter.")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--no-4bit", action="store_true", help="Disable QLoRA quantization for CPU/small-model smoke tests.")
    parser.add_argument("--group-by-length", action="store_true", help="Group similar-length training rows to reduce padding when batch size is greater than one.")
    parser.add_argument("--no-gradient-checkpointing", action="store_true", help="Disable activation checkpointing; uses more VRAM but can train faster when it fits.")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.no_4bit:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            trust_remote_code=True,
            dtype=torch.float32,
        )
    else:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=quantization,
            device_map="auto",
            trust_remote_code=True,
            dtype=torch.float16,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_gradient_checkpointing)
    model.config.use_cache = False
    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable()

    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    else:
        lora = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files={"train": args.train, "validation": args.validation})
    encoded = dataset.map(lambda row: encode_example(tokenizer, row, args.max_seq_len), remove_columns=dataset["train"].column_names)
    encoded = encoded.filter(lambda row: any(label != -100 for label in row["labels"]))

    training = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=not args.no_4bit,
        bf16=False,
        optim="adamw_torch" if args.no_4bit else "paged_adamw_8bit",
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=2,
        train_sampling_strategy="group_by_length" if args.group_by_length else "random",
        length_column_name="length",
    )
    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        data_collator=CausalCollator(tokenizer.pad_token_id),
    )
    checkpoints = sorted(Path(args.out).glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]) if path.name.rsplit("-", 1)[1].isdigit() else -1)
    trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved adapter to {args.out}")


if __name__ == "__main__":
    main()

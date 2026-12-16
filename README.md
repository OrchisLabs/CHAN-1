# CHAN-1 / chanforge

![CHAN-1 social card](branding/chan1-social-card.png)

**CHAN-1** — *Chaotic Heuristic Autoregressive Network* — is OrchisLabs' personal experimental small-model project: a Qwen3-4B fine-tune with imageboard-style casual conversation, retrieval-augmented wiki/meme knowledge, coding ability, memory, and explicit local tool calling.

Final checkpoint: **`chan1-v11`** (child-chain v11). See [docs/FINAL_RELEASE.md](docs/FINAL_RELEASE.md) for benchmark tables, selection rationale, and known limitations.

## What is in this repository

- Training, continuation-training, merging, quantization, and Ollama export code
- Interactive CLI with memory, wiki RAG, and confirmed local tool execution
- 4chan/MediaWiki/KnowYourMeme/GitHub/Pebble ingestion utilities
- Regression benchmark prompts and scoring harness
- Final benchmark summaries for `chan1-v11` and the parent-chain `chan1-v11s` alternate
- OrchisLabs/CHAN-1 branding assets
- Ollama Modelfile for the final checkpoint

## What is intentionally not in git

- Raw or processed training datasets
- Scraped corpus JSONL files
- Local user memory files
- Python virtual environments, dependencies, model merges, and GGUF files
- Secrets or credentials

Model weights are distributed as GitHub release assets rather than committed to git. The final release includes the LoRA adapter, GGUF builds, MLX export when available, checksums, and the optional wiki RAG index.

## Quickstart: run the released model

Install Ollama, download the final GGUF/Modelfile assets from the GitHub release, then run:

```bash
ollama create chan1-v11-final -f ollama/Modelfile.chan1-v11-final
ollama run chan1-v11-final
```

If a GGUF asset is split because GitHub's per-asset size limit is 2 GB, concatenate the parts before creating the model:

```bash
cat chan1-v11-final-q4_k_m.gguf.part-* > chan1-v11-final-q4_k_m.gguf
ollama create chan1-v11-final -f ollama/Modelfile.chan1-v11-final
```

For the full runtime with memory, retrieval, and tool execution:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
mkdir -p data/processed
# copy the release's wiki_rag.sqlite here if you want wiki/meme retrieval
python -m chanforge.chat_cli --model chan1-v11-final --workspace .
```

## Development setup

```bash
scripts/bootstrap.sh
```

Useful pipeline commands:

```bash
# collect source material into data/raw (not committed)
scripts/scrape_full.sh

# train a QLoRA adapter on a prepared dataset
scripts/train_t4.sh

# merge adapter, convert GGUF, and register with Ollama
ADAPTER=models/qwen-chan-lora OLLAMA_NAME=chan1-dev scripts/export_ollama.sh

# run the regression benchmark battery
scripts/run_regression_benchmarks.sh chan1-dev dev
```

The exact continuation-training invocation used for v11 is documented by the training logs in the release bundle. The high-level shape is:

```bash
python -m chanforge.train_qlora \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --train data/processed/continuation_train.jsonl \
  --validation data/processed/continuation_validation.jsonl \
  --adapter models/prior-adapter \
  --max-seq-len 1280 \
  --batch-size 1 \
  --grad-accum 16 \
  --learning-rate 5e-5 \
  --epochs 1 \
  --out models/next-adapter
```

## Repository layout

| Path | Purpose |
|---|---|
| `chanforge/` | Python package for ingestion, dataset building, training, retrieval, evaluation, and inference |
| `configs/` | Model/data source config plus benchmark prompt suites |
| `scripts/` | Shell entry points for scraping, training, conversion, export, and regression tests |
| `branding/` | Pixel/CRT OrchisLabs CHAN-1 identity assets |
| `benchmarks/` | Final summary JSON files, without raw benchmark transcripts |
| `docs/FINAL_RELEASE.md` | Final model selection report |
| `ollama/` | Portable Ollama Modelfile for the final release |

## Data and safety posture

The base model is [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), distributed under the Apache-2.0 license. Follow the upstream model license and the licenses of any source corpora when redistributing derivatives.

The git repository deliberately excludes training corpora. The project policy is CSAM-only content exclusion, plus ordinary dedupe/coherence quality filtering. Network examples are written for auditing and administering networks the user owns or is authorized to manage, not unauthorized intrusion.

This is a personal experimental model. It can be offensive, wrong, noisy, or overconfident. Do not treat benchmark scores as a safety evaluation.

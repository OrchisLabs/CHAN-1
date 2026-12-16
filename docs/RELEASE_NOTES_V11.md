# CHAN-1 v11 final

Final selected checkpoint: **`chan1-v11`** (child-chain v11).

CHAN-1 is an experimental Qwen3-4B fine-tune focused on casual imageboard-style conversation, coding assistance, explicit tool calling, memory, retrieval-augmented wiki/meme knowledge, and defensive own-network administration.

## Benchmark summary

| Suite | chan1-v10 | chan1-v10s | chan1-v11 | chan1-v11s |
|---|---:|---:|---:|---:|
| extended | 112/123 | 110/123 | 108/123 | **113/123** |
| hard | 57/69 | **62/69** | 60/69 | 59/69 |
| holdout | **47/53** | 44/53 | 46/53 | 46/53 |
| holdout2 | 43/57 | 43/57 | **45/57** | 42/57 |
| holdout3 | 40/57 | 42/57 | **43/57** | 40/57 |
| holdout4 | 42/57 | 41/57 | **43/57** | 38/57 |
| network | 3/10 | **6/10** | **6/10** | **6/10** |
| **total** | 344/426 | 348/426 | **351/426** | 344/426 |

`chan1-v11` was selected because it had the best overall score, perfect casual-style regression, much better tool roundtrips than the parent-chain alternate, perfect Pebble-code regression, and stronger unseen-holdout generalization. `chan1-v11s` remains the code-heavy alternate.

## Assets

- `chan1-v11-final-q4_k_m.gguf.part-*` — recommended GGUF quality/size tradeoff. GitHub assets are limited to 2 GB, so concatenate the parts before use.
- `chan1-v11-final-q3_k_s.gguf` — smaller single-file GGUF with lower quality; use `Modelfile.chan1-v11-final-q3` with this variant.
- `chan1-v11-final-mlx-4bit.tar.zst.part-*` — MLX 4-bit export, split for the same asset-size limit.
- `chan1-v11-final-mlx-3bit.tar.zst` — smaller single-file MLX export.
- `chan1-v11-final-lora.tar.gz` — final LoRA adapter.
- `chan1-v11-wiki-rag.sqlite` — optional retrieval index used by the full CLI runtime.
- `CHAN-1-final-release-bundle.tgz` — benchmark outputs, vibe evaluations, side-by-side comparison, training logs, checksums, and branding.
- `CHAN-1-final-SHA256SUMS.txt` — checksums for all release assets.

## Reconstruct split assets

GGUF:

```bash
cat chan1-v11-final-q4_k_m.gguf.part-* > chan1-v11-final-q4_k_m.gguf
```

MLX 4-bit:

```bash
cat chan1-v11-final-mlx-4bit.tar.zst.part-* > chan1-v11-final-mlx-4bit.tar.zst
tar --zstd -xf chan1-v11-final-mlx-4bit.tar.zst
```

MLX 3-bit:

```bash
tar --zstd -xf chan1-v11-final-mlx-3bit.tar.zst
```

## Run with Ollama

```bash
ollama create chan1-v11-final -f Modelfile.chan1-v11-final
ollama run chan1-v11-final
```

For memory, wiki RAG, and confirmed local tool execution, use `chanforge.chat_cli` from the repository and place `chan1-v11-wiki-rag.sqlite` at `data/processed/wiki_rag.sqlite`.

## Known limitations

- Meme/wiki knowledge without retrieval is still weak at 4B scale.
- Retrieval can surface noisy or wrong wiki chunks for ambiguous slang terms.
- Network administration is improved but exact tool selection remains imperfect.
- The model can be offensive, wrong, noisy, or overconfident. This is an experimental release, not a safety-aligned production model.
- Training corpora are not included.
- MLX artifacts are conversion exports intended primarily for MLX/Apple-silicon users; they were not inference-tested on this Linux VM because the local MLX CUDA runtime lacks CUDA headers.

# CHAN-1 final v11 release candidate

**Selected winner:** `chan1-v11` — the child-chain v11 checkpoint.

## Why this checkpoint

`chan1-v11` has the best overall regression score and the best balance for the actual goals: casual imageboard-style conversation, tool calling, local/own-network administration, coding, and generalization to unseen prompts.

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

Aggregate category notes:

| Category group | chan1-v11 | chan1-v11s | winner |
|---|---:|---:|---|
| casual style | **60/60** | 59/60 | chan1-v11 |
| tool call + choice + roundtrip | **93/106** | 80/106 | chan1-v11 |
| Pebble code | **12/12** | 10/12 | chan1-v11 |
| wiki/meme RAG | **31/33** | **31/33** | tie |
| code generation | 51/67 | **56/67** | chan1-v11s |
| instruction following | 44/51 | **48/51** | chan1-v11s |
| imageboard casual | 7/9 | **9/9** | chan1-v11s |

`chan1-v11s` is the better code-heavy alternate, but it regressed hard on tool roundtrips and unseen holdout prompts. Since CHAN-1 is supposed to feel like a useful poster/companion rather than only a code generator, the child-chain `chan1-v11` is the final release candidate.

## Files

- `chan1-v11-final-q4_k_m.gguf` — quantized final model for Ollama/llama.cpp.
- `chan1-v11-final-lora.tar.gz` — final LoRA adapter archive.
- `Modelfile.chan1-v11-final` — portable Ollama Modelfile.
- `final-release/benchmarks-child-v11/` — winner benchmark outputs.
- `final-release/benchmarks-parent-v11s/` — alternate parent-chain benchmark outputs.
- `final-release/vibe_v11_child.json` — scripted personality evaluation for the winner.
- `final-release/vibe_v11s_parent.json` — scripted personality evaluation for the alternate.
- `final-release/custom_compare_v11.json` — side-by-side final qualitative comparison.
- `final-release/branding/` — OrchisLabs/CHAN-1 branding assets.

## Ollama install

Put the GGUF and Modelfile in the same directory, then run:

```bash
ollama create chan1-v11-final -f Modelfile.chan1-v11-final
ollama run chan1-v11-final
```

For the full local runtime with memory, wiki RAG, and confirmed tool execution, use the repo CLI:

```bash
python -m chanforge.chat_cli --model chan1-v11 --workspace /path/to/workspace
```

## Known limitations

- Meme/wiki knowledge without retrieval is still weak at 4B scale; use the RAG CLI for best results.
- Network administration improved substantially, but exact tool selection is still imperfect.
- The scripted vibe run for child v11 had one repeated/non sequitur reply; parent v11s was cleaner there but worse overall on tool use and holdout generalization.
- Retrieval can still surface noisy or wrong wiki chunks for ambiguous slang terms.
- This is a personal experimental checkpoint, not a public release.

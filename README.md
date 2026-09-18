# Fast LLM — 5.75× faster local inference, no training

Took **Qwen2.5-1.5B-Instruct** and made it dramatically faster on modest hardware
(i7-9750HF, GTX 1650 4GB, Windows) using only inference-time optimizations — no training,
no custom fine-tunes — then verified the speedup **and** the absence of quality loss with
three independent measurements.

> Full write-up with methods, research mapping, and raw data: **[REPORT.md](REPORT.md)**

## Results

| Configuration | tok/s | vs original | Quality cost |
|---|---|---|---|
| Original FP16 (doesn't fit 4GB VRAM → CPU offload) | 14.4 | 1.00× | — |
| Q8_0 quant (zero measurable loss) | 55.2 | 3.83× | **~0%** (PPL 7.881 vs 7.877) |
| **Q4_K_M + n-gram spec decoding + 8-bit KV cache (recommended)** | **83.0** | **5.75×** | +3.0% PPL |
| Q4_0 + n-gram + 8-bit KV cache (max speed) | 86.6 | 6.00× | +6.4% PPL |

Quality verification (identical inputs across all configs):

- **Perplexity** (Alice in Wonderland, 18×2048-token chunks): FP16 7.877 · Q8_0 7.881 · Q4_K_M 8.114 · Q4_0 8.376
- **24-question task suite** (math/logic/code/facts): optimized 15/24 vs original 13/24 — no drop
- **Side-by-side outputs**: wording drifts, meaning and correctness preserved on all 10 test questions

Key honest finding: classic draft-model speculative decoding (DeepMind/EAGLE-style) made things
**slower** here (27 vs 78 tok/s) — it pays off for big slow models with spare compute, not a 1.5B
model sharing a 4GB GPU. The n-gram variant (no draft model) gives a free gain instead.

## What's in this repo

```
├── REPORT.md              ← full project report (methods, research, caveats)
├── README.md              ← this file
├── Modelfile              ← Ollama model definition (optimized config)
├── START_CHAT.bat         ← recommended fast chat launcher (llama.cpp)
├── START_CHAT_MAX_SPEED.bat / START_CHAT_ZERO_LOSS.bat
├── .gitignore             ← excludes models/ and llama.cpp binaries (too big for git)
└── tools/
    ├── bench.py           ← speed+quality benchmark harness (starts its own server)
    ├── identity.py        ← side-by-side output comparison (baseline vs optimized)
    ├── eval_prompts.json  ← 24-question evaluation suite
    ├── alice_clean.txt    ← perplexity corpus (public-domain, gutenberg.org/files/11)
    ├── bench_*.json       ← raw speed/quality results, every config tested
    ├── identity_results.json
    └── ppl_*.log          ← raw perplexity logs (FP16, Q8_0, Q4_K_M, Q4_0)
```

## Reproducing

Models and binaries are **not** in git (size). Reproduce with:

1. **llama.cpp** — download `llama-b11034-bin-win-cuda-12.4-x64.zip` + `cudart-llama-bin-win-cuda-12.4-x64.zip`
   from https://github.com/ggml-org/llama.cpp/releases/tag/b11034, extract both into `tools/llama.cpp/`.
2. **Models** — download from https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF into `models/`:
   `qwen2.5-1.5b-instruct-q4_k_m.gguf` (1.12 GB, recommended), `qwen2.5-1.5b-instruct-q8_0.gguf` (1.89 GB, zero-loss),
   `qwen2.5-1.5b-instruct-fp16.gguf` (3.56 GB, original), optionally `q4_0`. Draft model: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF.
3. Double-click `START_CHAT.bat` (chat at `http://127.0.0.1:8080`), or benchmark:
   `python tools/bench.py "models/qwen2.5-1.5b-instruct-q4_k_m.gguf" --label mine --extra "--spec-type ngram-simple -ctk q8_0 -ctv q8_0"`
4. Perplexity: `tools/llama.cpp/llama-perplexity.exe -m <model> -f tools/alice_clean.txt -ngl 99 -c 2048`

## Using with Ollama

```bash
ollama create fast-qwen -f Modelfile   # Modelfile points at the Q4_K_M GGUF
ollama run fast-qwen
```

Measured on the project machine: **40.65 tok/s** when the desktop's other apps are hogging VRAM
(model split 38% CPU / 62% GPU), and ~78 tok/s when the GPU has ~1.5GB free — the 4GB card is
shared with Chrome/Edge/Discord/etc., so close some of those before chatting for max speed.
Even the CPU-split case is 2.8× the original model's speed.

Ollama copies the GGUF into its own blob store (`~/.ollama/models`), so the source `models/`
folder can be deleted after `ollama create` — the model keeps working.

Note: Ollama doesn't expose llama.cpp's n-gram speculation / KV-quant flags, so the last ~6%
of speed lives in the llama.cpp launch scripts above.

## Techniques applied

Q4_K_M quantization → full GPU offload → FlashAttention → n-gram speculative decoding → 8-bit KV cache.
See REPORT.md §3 for how each maps to what frontier labs publish (speculative sampling, EAGLE-2,
PagedAttention/vLLM, FlashAttention, distillation, prompt caching) and why some were deliberately not used here.

# Target models and memory math

Budget: a 16 GB computer, with peak RSS of the inference process under
**~11 GB** so the system, the desktop and a browser keep ~5 GB. Weights are `mmap`ed, so
they count toward RSS only as pages are touched — but decode touches every weight on every
token, so in steady state the whole file is resident. Plan as if it all counts.

Definitions used below:

- `P` = parameter count, computed from each `config.json` (attention + MLP + norms +
  embeddings + LM head), not taken from marketing names.
- Bits per weight (bpw): bf16 = 16, Q8_0 = 8.5 (32 int8 + one f16 scale per block),
  Q4_0 = 4.5 (32 nibbles + f16 scale), Q4_K ≈ 4.5. A llama.cpp `Q4_K_M` file is ≈ 4.9 bpw on
  average because it keeps some tensors (part of `ffn_down`, `attn_v`, output) at Q6_K.
- KV cache = `2 (K,V) × layers × kv_heads × head_dim × context × bytes`.
- Activations for decode are a few hidden-size vectors per layer — negligible (< 10 MB).
  Prefill scratch for a 512-token chunk is `512 × max(ffn, q_dim)` floats per buffer, a few
  hundred MB at most; logits are computed only for the last prompt token.
- Runtime overhead (code, tokenizer tables, thread stacks, allocator slack): budget 300 MB.

Figures are decimal GB (1e9 bytes). Verify against the downloaded file size before
relying on any of them; `tools/` will print the real numbers.

## Milestone: Llama 3.1 8B Instruct (must work)

`config.json`: 32 layers, hidden 4096, 32 query heads, 8 KV heads (GQA 4:1), head_dim 128,
FFN 14336 (SwiGLU), vocab 128256, untied LM head, RMSNorm, RoPE θ = 500000 with `llama3`
frequency scaling (factor 8, low/high freq factors 1/4, original context 8192).
Llama 3.2 shares the block but ships only 1B/3B text models; 3.1 8B is the 8B target.

`P` = 8.03 B (embedding 0.53 B + untied head 0.53 B).

| Component | bf16 | Q8_0 | Q4_K_M |
|---|---|---|---|
| Weights | 16.06 GB | 8.53 GB | ~4.9 GB |
| KV cache, 8K ctx, f16 | 1.07 GB | 1.07 GB | 1.07 GB |
| Prefill scratch (512-token chunk) | 0.3 GB | 0.3 GB | 0.3 GB |
| Runtime | 0.3 GB | 0.3 GB | 0.3 GB |
| **Total** | **~17.7 GB — does not fit** | **~10.2 GB — fits, tight** | **~6.6 GB — fits** |

- **bf16 does not fit.** Golden tests at full precision on the 8B model run layer by layer
  over the mmap (each layer's weights are paged in, used and can be dropped with
  `madvise(MADV_DONTNEED)`) or are done with Q8_0 against the bf16 reference logits.
- **Q8_0** fits the 11 GB budget with ~0.8 GB to spare; int8 KV (0.54 GB) adds headroom.
- **Q4_K_M** is the main performance target.

Decode is memory bound: each token reads every weight once. Upper bounds at Q4_K_M
(~4.9 GB/token): M1 (68 GB/s) ≈ 14 tok/s, M2/M3 (100 GB/s) ≈ 20 tok/s, M4 (120 GB/s)
≈ 24 tok/s. Achieved GB/s as a fraction of this is the headline benchmark number.

## Second architecture: Qwen3 8B (dense, QK-norm)

`config.json`: 36 layers, hidden 4096, 32 query heads, 8 KV heads, head_dim 128, FFN 12288,
vocab 151936, untied head, RMSNorm on Q and K per head before RoPE, RoPE θ = 1000000.

`P` = 8.19 B.

| Component | Q8_0 | Q4_K_M |
|---|---|---|
| Weights | 8.70 GB | ~5.0 GB |
| KV cache, 8K, f16 | 1.21 GB | 1.21 GB |
| Scratch + runtime | 0.6 GB | 0.6 GB |
| **Total** | **~10.5 GB — fits, very tight** | **~6.8 GB — fits** |

Qwen3 differs from Llama only in config-driven ways (QK-norm, θ, no RoPE scaling), which
is exactly what the config-driven `DecoderLM` must absorb with no new model class.

Newer releases (the Qwen3.5 family, newer Gemma and Llama generations) could not be
verified from the development sandbox, which has no access to Hugging Face. Before
Phase 6 starts, check their `config.json` files and redo this table; prefer a newer dense
~8B model as the second architecture if one fits with the same budget.

## Stretch: Mixture of experts

**Qwen3-30B-A3B does not fit.** 48 layers, hidden 2048, 128 experts (8 active, expert FFN
768), 4 KV heads. `P` = 30.5 B total, 3.0 B active.

| Quant | Weights | + KV 8K (0.81 GB) + 0.6 GB | Verdict |
|---|---|---|---|
| Q4_K_M | ~17.2–18.6 GB | ~19 GB | Exceeds physical RAM |
| Q3_K_M | ~13.1–14.7 GB | ~15 GB | Exceeds the 11 GB budget |

Streaming experts from SSD through the page cache is possible (only 3 B parameters are
touched per token), but which experts are touched changes every token, so the resident set
still grows toward the whole file and the OS would thrash. Not a target on 16 GB.

**MoE path proof: OLMoE-1B-7B** (16 layers, hidden 2048, 64 experts, 8 active, expert FFN
1024, 16 KV heads, vocab 50304). `P` = 6.9 B total, ~1.3 B active.

| Quant | Weights | KV 4K f16 | Total |
|---|---|---|---|
| Q8_0 | 7.35 GB | 0.54 GB | ~8.5 GB |
| Q4_K_M | ~4.1 GB | 0.54 GB | ~5.2 GB |

Qwen1.5-MoE-A2.7B (14.3 B total, ~8.8 GB at Q4) is the fallback if OLMoE's router
details turn out to need special handling we do not want.

## Test models

| Model | Shape | `P` | bf16 | Q8_0 | Use |
|---|---|---|---|---|---|
| Random toy config | 2 layers, hidden 64, 4 heads, 2 KV heads, vocab 256 | ~0.1 M | — | — | Unit tests, no download |
| SmolLM2-135M | 30 layers, hidden 576, 9 heads, 3 KV heads, tied head | 0.135 B | 0.27 GB | 0.14 GB | CI golden tests (small download) |
| TinyLlama 1.1B | 22 layers, hidden 2048, 32 heads, 4 KV heads | 1.10 B | 2.20 GB | 1.17 GB | Local golden tests, Llama-shaped |

SmolLM2-135M uses the Llama block with a tied head and GQA 3:1, so it exercises the same
code path as the 8B target at a size CI can download and run in seconds.

## Example: will this model fit, and does it work?

Pick by free memory: the "Total" rows above, plus what you keep open. On a 16 GB laptop with a
browser running, that is Qwen3 8B at Q4_K_M; with 4 GB free, Qwen3 0.6B.

```sh
mkdir -p models/gguf
curl -L -o models/gguf/Qwen3-8B-Q4_K_M.gguf \
    https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf      # 5.0 GB
curl -L -o models/gguf/Qwen3-0.6B-Q8_0.gguf \
    https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf    # 0.6 GB
```

Checkpoints in Hugging Face's own layout load too:

```sh
python3 tools/download_model.py HuggingFaceTB/SmolLM2-135M-Instruct
bazel run --config=opt //examples/rml_chat:rml-chat -- $PWD/models/SmolLM2-135M-Instruct
```

Check the peak against the table with GNU time (`apt install time`):

```sh
bazel build --config=opt //examples/rml_chat:rml-chat
/usr/bin/time -f "peak %M KB" .bazel/bin/examples/rml_chat/rml-chat \
    models/gguf/Qwen3-8B-Q4_K_M.gguf --ctx 8192 --prompt "Plan three dinners from rice, eggs and spinach. /no_think"
```

If memory is still short, `--kv i8` halves the KV cache and `--ctx 2048` quarters it. A small model
is quick but gets facts wrong: asked for the memory budget of this very page, Qwen3 0.6B read out a
number from the wrong table.

# rml against llama.cpp

Qwen3 8B, Q4_K_M (`Qwen/Qwen3-8B-GGUF`, 4.68 GiB), both engines reading the same file.
Median of three runs each, alternating, on an otherwise idle machine, 2026-12-26.

| | rml | llama.cpp | rml / llama.cpp |
|---|---|---|---|
| Reading a 172-token prompt | 53.0 tok/s | 47.9 tok/s | 1.11x |
| Writing 32 tokens | 7.7 tok/s | 4.9 tok/s | 1.58x |
| Peak RSS | 4.7 GB | 9.6 GB | 0.49x |

Runs ranged over 50.2–56.8 (prompt) and 7.4–7.9 (reply) for rml, 43.5–48.0 and 4.7–5.8 for
llama.cpp.

- Machine: Intel Xeon at 2.10 GHz with AVX-512 VNNI and AMX, 4 vCPUs, 16 GB, a shared cloud VM.
- llama.cpp: commit 5595b90, `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON`, GCC, default options.
  Its peak RSS includes a rearranged copy of the weights; rml multiplies from the file mapping.
- rml: `--config=opt`, f16 KV cache, greedy sampling.

## What made the difference

The same 8B model on the same machine, rml before and after each change:

| | Prompt | Reply |
|---|---|---|
| Baseline SSE2 loops | 2.6 tok/s | 2.4 tok/s |
| AVX-512 VNNI dot products | 9.7 | 4.7 |
| 16-row panels for prompts | 44.8 | 5.3 |
| Prefetching, vectorized f16 and attention | 53.0 | 7.7 |

A reply reads every weight from memory once per token, so its speed is memory bandwidth;
prefetching across the hardware prefetcher's 4 KiB page limit is what passed llama.cpp. See the
comments in `rml/quant/dot_x86.cc`. (The two middle rows are single runs, on shorter prompts.)

## AVX2 only, as on most desktops

The same VM type on another day (2.30 GHz, so slower throughout), 2026-12-26, median of three
alternating runs. "AVX2" limits rml with `RML_X86_ISA=avx2` and builds llama.cpp with
`-DGGML_NATIVE=OFF` and AVX2, FMA, F16C and BMI2 on.

| | rml | llama.cpp | rml / llama.cpp |
|---|---|---|---|
| AVX2, 172-token prompt | 20.3 tok/s | 14.3 tok/s | 1.42x |
| AVX2, 24-token reply | 5.5 tok/s | 4.8 tok/s | 1.14x |
| Everything the CPU has, prompt | 39.3 tok/s | 37.9 tok/s | 1.04x |
| Everything the CPU has, reply | 5.9 tok/s | 3.8 tok/s | 1.55x |

This is a server CPU running AVX2 code, not a desktop: core count, clock and memory differ.

## Does it say the same thing?

Every kernel is tested against its scalar reference. A 48-token greedy reply is the same from
the scalar, AVX2 and AVX-512 kernels and from llama.cpp except at one near-tie: after "The sky
appears blue", llama.cpp and rml's scalar and AVX2 kernels continue " because", rml's AVX-512
kernels and its build before this work " due". Llama.cpp puts the two 0.1 to 1 apart, depending
on how the prompt is batched, with the next candidate about 5 lower. The order of f32 additions
is enough to tip such a tie.

## Limits

One model, short contexts and no real desktop yet. Q8_0 and Q4_0 weights have fast dot products
but no panels, so their prompts go row by row.

## Reproduce

```sh
bazel build --config=opt //examples/rml_chat:rml-chat
.bazel/bin/examples/rml_chat/rml-chat Qwen3-8B-Q4_K_M.gguf -p "$PROMPT" --max-tokens 32 --temp 0 --threads 4
llama-bench -m Qwen3-8B-Q4_K_M.gguf -t 4 -p 172 -n 32
```

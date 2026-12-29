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

## Tiles, guessing ahead and the prompt cache

rml against itself before these changes (commit 3d35065), 2026-12-29, the same VM type with AMX,
4 threads, greedy. Two sets of two alternating runs, medians of each. "After" runs with
`--draft Qwen3-0.6B-Q8_0.gguf --prompt-cache DIR`.

| | Before | After | Speedup |
|---|---|---|---|
| 8B Q4_K_M, reading a 133-token prompt | 40, 49 tok/s | 121, 138 tok/s | 3.0x, 2.8x |
| 8B, 48 tokens of open text | 7.9, 8.9 | 9.5, 10.9 | 1.2x, 1.2x |
| 8B, rewriting code from the prompt, 96 tokens | 7.4, 8.7 | 57, 64 | 7.7x, 7.4x |
| 0.6B Q8_0, 96 tokens of open text | 53, 58 | 62, 64 | 1.15x, 1.1x |
| 8B, a new process asks again about a 785-token prompt, 1 token | 18.9, 16.8 s | 0.51, 0.44 s | 37x, 38x |

Open text depends on the question: six others averaged 1.41x (8.9 to 12.6 tok/s), from 1.2x for
a recipe to 1.6x for advice. Peak RSS was 5.8 GB. With `RML_X86_ISA=avx512`, as on a CPU without
AMX, one run gave 1.17x, 0.97x, 3.3x, 0.96x and 21x.

Greedy text is the same with and without guessing when the CPU has AMX. It can differ from the
earlier version, whose kernels added floats in another order: 5 of 8 open replies did, each from
a token whose two best logits were 0.02 to 0.31 apart.

`--draft` can also cost time. Summarizing a page (a 1,094-token prompt) in 48 to 64 tokens ran at
5.9 to 7.1 tok/s with it and 7.3 to 8.5 without, 15 to 20% slower: few guesses were right, and the
small model first has to read the end of the prompt. Leave it out for such work.

To see it on your own question (the last lines printed are the speeds); this one gave 7.2 tok/s,
no gain: Qwen3 8B explains itself for about 90 tokens before it starts to copy the file.


```sh
bazel build --config=opt //examples/rml_chat:rml-chat
.bazel/bin/examples/rml_chat/rml-chat models/gguf/Qwen3-8B-Q4_K_M.gguf --temp 0 --max-tokens 96 \
    --draft models/gguf/Qwen3-0.6B-Q8_0.gguf \
    -p "Rename the class MappedFile to FileMapping and print the file. /no_think
$(cat rml/io/mapped_file.h)"
```

What did not help:

- A 4-bit copy of the 0.6B model guessing for the original: 0.91x. The copy still has half the
  bytes to read.
- 2 MB pages for the KV cache: half the page faults, no measurable time.
- Retuning when the draft model rests (not counting its first read as a loss, resting later or
  for less long, trusting it less after wrong guesses): within the 10% noise of the machine on
  ten prompts, and summaries stayed slower.
- Mapping the weights' pages from background threads at start: 0.43 to 0.55 s against 0.40 s.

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

## Q8_0 and Q4_0

Qwen3 0.6B, 2026-12-27, 2.10 GHz, a noisier machine: median of three alternating runs, a
172-token prompt and a 48-token reply. The Q4_0 file is `llama-quantize`'s conversion of the
Q8_0 one. "Before" is rml without panels for these formats.

| | rml before | rml | llama.cpp | rml / llama.cpp |
|---|---|---|---|---|
| Q8_0 prompt, AVX2 | 102 tok/s | 214 tok/s | 160 tok/s | 1.33x |
| Q8_0 reply, AVX2 | 36.7 | 37.9 | 28.8 | 1.32x |
| Q8_0 prompt, AVX-512 VNNI | 83 | 319 | 411 | 0.78x |
| Q8_0 reply, AVX-512 VNNI | 35.1 | 34.9 | 58.7 | 0.59x |
| Q4_0 prompt, AVX2 | | 223 | 197 | 1.13x |
| Q4_0 reply, AVX2 | | 41.0 | 37.2 | 1.10x |
| Q4_0 prompt, AVX-512 VNNI | | 330 | 370 | 0.89x |
| Q4_0 reply, AVX-512 VNNI | | 42.9 | 46.9 | 0.91x |

rml writes its reply after the prompt and samples each token; `llama-bench` starts from an empty
context and does not sample, so the reply rows flatter llama.cpp. With both starting from a
near-empty context, Q8_0 on AVX-512 was 38.6 against 49.1 tok/s (0.79x), still behind. The
Q8_0 AVX-512 replies were timed with a row kernel that was then dropped for lack of a clear gain;
without it, two later runs gave 32 and 38 tok/s. rml could
not load the Q4_0 file before: `llama-quantize` pads tensor shapes to four dimensions.

## Does it say the same thing?

Every kernel is tested against its scalar reference. A 48-token greedy reply is the same from
the scalar, AVX2 and AVX-512 kernels and from llama.cpp except at one near-tie: after "The sky
appears blue", llama.cpp and rml's scalar and AVX2 kernels continue " because", rml's AVX-512
kernels and its build before this work " due". Llama.cpp puts the two 0.1 to 1 apart, depending
on how the prompt is batched, with the next candidate about 5 lower. The order of f32 additions
is enough to tip such a tie.

## Limits

Two models, short contexts and no real desktop yet. On AVX-512 CPUs llama.cpp is
faster with Q8_0 and Q4_0 weights.

## Reproduce

```sh
bazel build --config=opt //examples/rml_chat:rml-chat
.bazel/bin/examples/rml_chat/rml-chat Qwen3-8B-Q4_K_M.gguf -p "$PROMPT" --max-tokens 32 --temp 0 --threads 4
llama-bench -m Qwen3-8B-Q4_K_M.gguf -t 4 -p 172 -n 32
```

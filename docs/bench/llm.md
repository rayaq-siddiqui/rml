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

## Guessing ahead and keeping prompts

rml at commit 3d35065 against rml with packed AVX-512 products, `--draft` (Qwen3 0.6B Q8_0) and
`--prompt-cache`, 2026-12-29. Intel Xeon at 2.60 GHz with AVX-512 VNNI and no AMX, 4 vCPUs, a
shared cloud VM. Greedy; median of three runs, each of two alternating rounds.

| | Before | After | Speedup |
|---|---|---|---|
| Qwen3 8B, reading a prompt | 40.2 tok/s | 64.2 tok/s | 1.4–1.8x |
| Qwen3 8B, free text, 48 tokens | 7.9 tok/s | 11.6 tok/s | 1.4–1.7x |
| Qwen3 8B, editing text from the prompt, 96 tokens | 7.5 tok/s | 31.2 tok/s | 3.9–4.9x |
| Qwen3 0.6B, 96 tokens | 47.2 tok/s | 51.7 tok/s | 1.0–1.2x |
| Second question about a document, new process | 20.9 s | 0.76 s | 27–29x |

The last row does not reread the document; it is not faster arithmetic. The edit is fast because
most of the reply can be copied from the prompt, and a reply that repeats nothing gains only what
the 0.6B model guesses right. llama.cpp was not timed here.

Editing text, the case that gains most:

```sh
bazel build --config=opt //examples/rml_chat:rml-chat
.bazel/bin/examples/rml_chat/rml-chat models/gguf/Qwen3-8B-Q4_K_M.gguf --temp 0 --max-tokens 200 \
    --draft models/gguf/Qwen3-0.6B-Q8_0.gguf \
    --prompt "Rename Status to Result in this code and print all of it: $(sed -n 1,40p rml/llm/gguf_tokenizer.cc) /no_think"
```

## Does it say the same thing?

Every kernel is tested against its scalar reference. A 48-token greedy reply is the same from
the scalar, AVX2 and AVX-512 kernels and from llama.cpp except at one near-tie: after "The sky
appears blue", llama.cpp and rml's scalar and AVX2 kernels continue " because", rml's AVX-512
kernels and its build before this work " due". Llama.cpp puts the two 0.1 to 1 apart, depending
on how the prompt is batched, with the next candidate about 5 lower. The order of f32 additions
is enough to tip such a tie.

## Limits

Two models, short contexts and no real desktop yet. On AVX-512 CPUs llama.cpp is
faster with Q8_0 and Q4_0 weights in the runs above, which predate the packed AVX-512 products
and have not been repeated.

## Reproduce

```sh
bazel build --config=opt //examples/rml_chat:rml-chat
.bazel/bin/examples/rml_chat/rml-chat Qwen3-8B-Q4_K_M.gguf -p "$PROMPT" --max-tokens 32 --temp 0 --threads 4
llama-bench -m Qwen3-8B-Q4_K_M.gguf -t 4 -p 172 -n 32
```

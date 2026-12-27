# Kernels

One section per kernel: what it computes, its scalar reference, the tiling and
register budget, the test that ties it to the reference, and measured speed. Numbers
are from `bazel run --config=opt //rml/<module>:<name>_benchmark`; the machine is stated
with each table. The machine to optimize for is Linux x86-64.

## GEMM — `rml/linalg/gemm.h`

`C = alpha * A B + beta * C` on f32. Operands are `MatrixView`s with a row and a column
stride, so `A^T` is a view with swapped strides and costs no copy.

**Reference: `GemmRef`.** The textbook triple loop, accumulating each dot product in
`double`. It is slow on purpose: it is the ground truth, and the double accumulator
makes its result close enough to exact that tolerances on faster kernels reflect only
their own rounding.

**Packed micro-kernel: `Gemm`.** The Goto/BLIS scheme with interchangeable
micro-kernels, chosen at run time from the CPU's features:

| Kernel | Tile (MR x NR) | Registers | Where |
|---|---|---|---|
| AVX-512 (`_mm512_fmadd_ps`) | 12 x 32 | 24 zmm accumulators, 2 B, 1 broadcast | x86-64 with AVX-512F |
| AVX2 + FMA | 6 x 16 | 12 ymm accumulators, 2 B, 1 broadcast | x86-64 with AVX2 and FMA |
| Portable (GCC/Clang vector extensions) | 6 x 8 SSE, 8 x 12 NEON | below | everywhere |

The x86 kernels are compiled with `__attribute__((target(...)))`, so the baseline build
still runs on any x86-64. `internal::GemmWithKernel` runs a chosen kernel for tests and
benchmarks.

- k is cut into 256-deep slices. For each slice, B is packed into `NR`-column panels
  (k-major, zero-padded at the right edge) and each 96-row block of A into `MR`-row
  panels, so the micro-kernel reads two contiguous streams whatever the operands'
  strides. Transposed views cost only a strided pack.
- The micro-kernel holds an `MR x NR` tile of C in registers and does one rank-1 update
  per step of k: `NR / 4` vector loads of B, `MR` scalar broadcasts of A,
  `MR * NR / 4` vector multiply-adds.
- Register budget: x86-64's baseline SSE has 16 vector registers, enough for a 6 x 8
  tile (12 accumulators, 2 B vectors, 1 broadcast). NEON has 32, enough for 8 x 12
  (24 accumulators, 3 B vectors, broadcasts). That tile does 24 multiply-adds per 3
  loads instead of 12 per 2.
- Cache budget: a packed A block (96 x 256 floats, 96 KB) sits in L2, and one B panel
  (256 x NR floats, at most 32 KB) sits in L1 while the micro-kernel sweeps the A block.
- A single-row A (matrix x vector, the decode step) skips packing. Each row of B is
  added, scaled, into a chunk of C (a vectorized axpy per kernel's instruction set), so
  B streams once in order. Chunks are split across threads.
- A with at most 32 rows (a small batch through a linear layer) also skips packing, which would cost about as much as the arithmetic.
  Row tiles that share a column panel of B run back to back, so the panel is read from
  memory once. A tile of up to 8 rows by 48 columns of C
  (AVX-512: 24 zmm accumulators, 3 B vectors, 1 broadcast) or 4 by 24 (AVX2: 12 ymm)
  stays in registers. Each step of k loads the tile's slice of one B row once and
  multiplies it into every row. Partial tiles use masked loads and stores. Every loop
  over the tile is fully unrolled: otherwise GCC keeps the accumulator array in memory
  and stores all 24 registers on every step of k, which halved the speed. Each step
  reads a row of B in a new page, where the hardware prefetchers stop, so the rows
  8 steps ahead are prefetched by hand. 8 x 256 x 1024 runs at 80 GFLOP/s on one
  core, and 8 x 512 x 784 at 78 (120 on four). On the zoo's batch-8 graphs on one
  thread, gan_generator went from 0.50 to 0.15 ms and the RNN from 4.1 to 1.9 ms. At
  16 and 32 rows (a conv's 32 output channels against 864 x 303 patches) the streaming
  path runs at 88–89 GFLOP/s on one core, against 41–60 packed. At 64 rows packing wins
  again (72 against 67).
- Against a weight that is already packed there is no copy to save, so few-row products
  use the packed copy too: from 12 rows, or from a single row on AVX-512, where a tile that
  reads A in place spans one, two or four panels so that few rows still fill two FMA ports.
  It prefetches 16 steps ahead because the weights stream from L2. Unpacked products of at
  most 128 columns use the same tile and copy neither side. A short remainder of rows is shared with the tile before it:
  16 rows run as 8 + 8, not 12 + 4.
- A stride-1 convolution on AVX-512 skips packing altogether (`GemmScatteredPanel`): a run
  of 16 outputs reads 16 adjacent floats at each channel and tap, so the kernel loads them
  from the image through a table of offsets, masked at the end of an output row.
- 3x3 convolutions at stride 1 with 16 or more channels on both sides use Winograd's
  F(4x4, 3x3) (`rml/graph/winograd.h`): 36 small matrix products replace the direct one and
  need a quarter of its multiplies. A panel holds 32 tiles, taken across images when they
  are small. The price is accuracy: about 4x the rounding error of a direct float32 sum
  (relative RMS 2e-6 against 5e-7 at 96 channels, measured on uniform random data).
- Sigmoid, tanh, erf, silu and gelu have AVX-512 versions that replace the divide (16 cycles
  on one port) with a reciprocal estimate and a Newton step; tanh comes from expm1.
- Each tile of C is prefetched before the micro-kernel computes it, since its lines are
  usually out of cache. The AVX-512 kernel has a version per edge size, so 64 rows cost
  5 1/3 tiles rather than 6.
- A convolution is the product of the filters `[O, C k k]` and the image's patches
  `[C k k, OH OW]`. The filters are packed once when the graph loads (`PackedA`), and the
  patches are copied from the padded image straight into B panels (`PackPatches` in
  `rml/graph/kernels.cc`), one panel and one k slice at a time, so each panel is in L1
  for all the filters (`GemmPanel`). No patch matrix is ever formed.
- Work is split over (96-row block, 192-column chunk) pairs, and each pair owns disjoint
  tiles of C. A worker repacks A only when its row block changes. B is packed once per
  k slice, in parallel over column chunks.
- With fewer than four such pairs per thread, a fixed 192-column chunk leaves threads
  idle: 64 x 1024 is six chunks on four threads, two rounds for 5.3 chunks of work.
  Packed B panels are contiguous, so a task's column chunk can be any multiple of `NR`.
  The driver then picks the width, up to four chunks, whose slowest thread computes the
  fewest panels. 64 x 256 x 1024 against a packed weight (`BM_GemmPackedB`) takes 104 µs
  on four threads, against 286 on one. In two interleaved runs at four threads,
  torch_rnn_b64 went from 10.5 / 9.8 ms to 5.2 / 5.0 ms, and torch_lstm_b64 from
  17.5 / 16.3 ms to 15.6 / 13.0 ms.
- A constant weight with more than 32 rows on the other side is packed once, when the
  graph compiles (`PackedB` / `GemmPackedB`), instead of on every call. In two
  interleaved runs each at four threads, torch_lstm_b64 went from 53 / 45 ms to
  33 / 37 ms, and torch_mlp_b64 from 1.05 / 1.39 ms to 0.82 / 0.82 ms.
- `alpha` and `beta` are applied when a tile is stored: `beta` on the first k slice
  (never reading C when it is 0), and plain accumulation on later slices.

**Test:** `gemm_test` compares every kernel the CPU supports (and `kAuto`) with
`GemmRef` over these cases:

- shapes from 1 x 1 x 1 to 200 x 401 x 257, ragged against every panel and block
  size, including k = 1;
- empty dimensions and every transpose combination;
- non-trivial `alpha` and `beta`;
- a padded `ldc`, whose padding must be left untouched;
- 1–8 threads;
- single-row products through the matrix-vector path, with and without a transposed B;
- 2–32-row products through the streaming path, with full and partial column tiles and
  a transposed A.

The tolerance is an absolute `4e-6 * (k + 1)` for inputs in [-1, 1], because f32
accumulation error grows with k. The suite also runs under ASan, UBSan and TSan. The
8 x 12 NEON tile is compiled and tested only on ARM (the Mac, or QEMU).

| Linux x86_64 container (4 vCPUs, Xeon @ 2.8 GHz, AVX-512), GCC 13 `-O3` | 1 thread | 4 threads |
|---|---|---|
| `GemmRef` 256³ | 1.5 GFLOP/s | — |
| `Gemm` 64³ | 67 GFLOP/s | 67 GFLOP/s |
| `Gemm` 256³ | 117 GFLOP/s | 152 GFLOP/s |
| `Gemm` 1024³ | 113 GFLOP/s | 376 GFLOP/s |
| `Gemm` 1 x 1024 x 1024 (matrix-vector) | 26 GB/s | 33 GB/s |
| `Gemm` 1 x 4096 x 4096 (matrix-vector) | 19 GB/s | 60 GB/s |

The AVX-512 kernel is 6–7x the SSE-only portable kernel it replaced on this machine
(16.5 and 60 GFLOP/s for 1024³ on 1 and 4 threads). The axpy baseline before that ran
at 8–10 GFLOP/s on one thread.

## Quantized dot products — `rml/quant/dot.h`

`VecDot(type, w, x, n)` is one weight row in its stored format against activations
quantized to int8 on the fly, the inner loop of a decode-time matrix-vector product.

- **Pairing.** Q8_0 and Q4_0 weights dot against Q8_0 activations: 32 int8 and an f16
  scale per block. Q4_K, Q5_K and Q6_K dot against Q8_K activations: 256 int8, an f32
  scale, and the sum of each group of 16 (`bsums`).
- **Integer core.** Within a block every product is exact int32. For Q4_K and Q5_K the
  sub-block minimum term is `min * (bsums[2j] + bsums[2j+1])`, so it costs one
  multiply instead of 32. Only block scales are float, applied once per block. The
  int32 bound is far from overflow: Q6_K's worst sub-block sum is 16 · 32 · 128 · 128.
- **Kernel.** Each block is unpacked into an aligned int8 array in element order
  (shifts and masks, vectorized by the compiler), then dotted 16 or 32 lanes at a time.
  With ARMv8.4 dotprod (every Apple Silicon core) that is `sdot`: 16 int8 pairs into
  four int32 lanes per instruction, so a 32-element block is two `sdot`s and one
  horizontal add. Elsewhere a plain widening loop, which baseline SSE2 lowers to
  unpacks and `pmaddwd`.
- **Reference.** `VecDotRef` decodes each element on its own, as written in
  `blocks.h`, and accumulates the same int32 sums. Both functions share the float
  combination step, so the test compares them with `EXPECT_FLOAT_EQ` (they differ only
  if the compiler contracts that step into an FMA differently). The test also checks
  the reference against the f64 dot of the dequantized rows, and against the true f32
  dot within the activation rounding error. Sizes are 1–17 blocks per type, under ASan
  and UBSan too. The `sdot` path is compiled and tested only on ARM (the Mac, or QEMU).

| Linux x86_64 container, GCC 13 `-O3`, SSE2, 4096 elements, 1 thread | Reference | Kernel |
|---|---|---|
| Q8_0 | 1.2 µs | 1.2 µs |
| Q4_0 | 3.9 µs | 1.3 µs |
| Q4_K | 12.9 µs | 1.1 µs |
| Q5_K | — | 1.4 µs |
| Q6_K | 13.7 µs | 2.9 µs |

SSE2 has no int8 multiply, so on x86 every product goes through int16. These numbers
are a floor; the target is the `sdot` path.

`llm::MatMul` uses these whenever the weight type has a quantized dot and the caller
passes scratch for the quantized input (`QuantizedInputBytes`): each input row is
quantized once, then output rows are split across the thread pool in grains of 16,
each one `VecDot`; x86-64 takes 16 rows at a time (below). Without scratch, or for float weights, it falls back to
dequantize-and-f32. `DecoderLM` sizes the scratch in `Reserve`, so decoding stays
allocation-free. Rounding activations to int8 moves toy-model logits by about 1e-2
against the float reference, which is what llama.cpp does too.

### x86-64 — `rml/quant/dot_x86.h`

`VecDot` and its many-row forms pick AVX2, AVX-512 VNNI or AMX kernels from the CPU at run time.
`RML_X86_ISA=avx512|avx2|none` caps the choice, to time or debug an older CPU's path.

`PanelDots` takes 16 weight rows and any number of inputs, and has two ways to do it:

- **Up to 3 inputs, a reply's case: the rows in place.** With VNNI the 16 rows go through one
  block column at a time. For Q8_0 and Q4_0 a 512-bit register holds two rows' blocks, so 8
  accumulators cover all 16. What the input alone contributes is worked out once per block and
  shared by the rows. Each block prefetches the one 16 rows on: a reply's speed is memory
  bandwidth, and hardware prefetchers stop at 4 KiB pages.
- **From 4 inputs, a prompt's case: panels.** The 16 rows are rearranged so that one register holds
  four consecutive weights of each, and the panel then serves up to 64 inputs, so the packing is
  paid once.
- **AMX.** The same panel is a weight tile as it stands. `tdpbssd` or `tdpbsud` multiplies it with
  16 inputs at once, 64 in flight over four sum tiles, because a product takes about 50 cycles but
  one can start every 16. Linux must grant the process tiles first; without that, or without AMX,
  the VNNI panels run.

The test compares every kernel with `VecDotRef` at each instruction set the machine has, for 1 to 85
inputs. Speeds against llama.cpp are in [bench/llm.md](bench/llm.md).

## Attention — `rml/llm/attention.h`

A prompt's attention is a matrix product, so from 4 queries on `Attend` works in blocks: up to 32
queries against 64 keys through `linalg::Gemm`, a vectorized softmax (`ExpInPlace`,
`rml/core/fast_exp.h`) that keeps the running maximum per query, then a second product with the
values. An 828-token prompt on Qwen3 0.6B went from about 200 to over 400 tok/s with this and the
AMX panels. What follows describes the path for one query, a reply's.

`Attend` is one pass of online softmax over the KV cache. A task is one kv head and
one query position, so the `group = num_heads / num_kv_heads` query heads that share a
kv head are handled together: each key and value row is read once per group, not once
per query head. Keys are taken 32 at a time; the tile's scores live in a
`[group, 32]` stack array and the running output in `[group, head_dim]` (at most
32 KiB, so it stays in L1). Each tile folds its maximum into the running maximum
first, so the output is rescaled once per tile rather than once per key. The dot
product keeps four partial sums. `AttendRef` is the textbook version — every score,
softmax, weighted sum — and the test holds the two within 2e-5 and checks threaded
output is bit-identical to serial.

Llama-3-8B layer shape (32 heads, 8 kv heads, 128 dims), one decode step on one x86
core, `--config=opt`:

| Context | `AttendRef` | `Attend` (f32 KV) | `Attend` (f16 KV) | `Attend` (int8 KV) |
|---|---|---|---|---|
| 512 | 3.3 ms | 1.3 ms | 1.6 ms | 1.3 ms |
| 4096 | 64 ms | 25 ms | 32 ms | 19 ms |

(int8 column measured in a later session: f32 1.8 / 23 ms, f16 1.7 / 25 ms in that run.)

With an f16 cache (`KvCache` takes a dtype; `DecoderLM::NewCache` defaults to f16)
each key and value row is widened into a `head_dim` stack buffer as it is read, by
`HalfToFloat` (`rml/core/dtype.h`): shift exponent and mantissa into f32 position and
multiply by 2^112, branch-free and bit-exact against `Float16::ToFloat` on all 65536
halves. On SSE2, with no F16C, the conversion costs more than the halved memory
traffic saves; on Apple Silicon `fcvtl` makes it nearly free, and the cache is half
the size either way.

An int8 cache (`DType::kI8`) stores each group of up to 32 channels of a head as
`round(x / s)` with one f32 scale `s = max|x| / 127`, so 1.125 bytes per entry at
head_dim 128. A row is widened by one multiply per entry into the same stack buffer.
That conversion is cheaper than f16's on SSE2, and the cache is under half the size of
f16, so int8 is the fastest of the three at 4096 tokens here. `AttendRef` decodes the
same entries per element, and the test holds the two within 2e-5. On the toy models,
logits stay within 5% of an f32 cache's (`DecoderTest.Int8CacheStaysCloseToF32`).

## Decoder fusions — `rml/llm/kernels.h`

Each fusion removes a pass over an activation buffer, or a buffer altogether:

- **Shared input.** `MatMulMany` runs q, k and v off one normalized input. The input is
  quantized once, and the rows of all three matrices go into one `ParallelFor`, so one
  dispatch covers all of them instead of three. The gate and up projections share
  their input the same way. This is the RMSNorm + quantize fusion in effect: the
  normalized row is quantized once per layer half, not once per matrix.
- **Gated FFN.** `MatMulGlu` computes a gate row and the matching up row in the same
  task and writes `act(gate) * up` directly, so the `up` buffer is gone. `act` is SiLU
  (SwiGLU: Llama, Qwen, Mistral) or GELU's tanh approximation (GeGLU: Gemma).
- **Residual add.** `MatMul(..., accumulate = true)` adds into `y`. The output and down
  projections write into the residual stream, which removes the `proj` and `ffn_out`
  buffers and the add loops. The MoE path adds each expert's weighted output straight
  into the stream.
- **RoPE** was already applied in place to q and k.

`kernels_test` holds each fused kernel bit-identical to the unfused sequence (F32, F16,
Q8_0, Q4_0; serial and pooled). `decoder_benchmark` measures one decode step of a
random-weight Llama-shaped model (hidden 2048, 2 layers, FFN 5632, vocab 8192):

| Linux x86_64 container, 4 cores, SSE2, median of 3 (2 runs each) | Unfused | Fused |
|---|---|---|
| Q8_0, context 128, 1 thread | 38.6 / 43.2 ms | 43.5 / 40.3 ms |
| Q8_0, context 1024, 4 threads | 18.0 / 17.8 ms | 16.0 / 17.3 ms |
| Q4_0, context 128, 4 threads | 15.2 / 15.8 ms | 15.1 / 15.7 ms |

The difference falls within run-to-run noise here: at decode the weight reads dominate,
and the activation buffers removed are a few KB. What the fusions do buy is fewer
thread-pool dispatches per layer (4 instead of 7 in a dense block) and a smaller
workspace. Dispatch overhead matters more at Apple Silicon's per-token speeds; the Mac
comparison against llama.cpp will show how much.

## Strided copies — `rml/core/tensor.cc`

`Contiguous`, `Clone` and `CopyFrom` all go through `StridedCopy`. Graph ops call it
whenever a view has to be materialized: a reshape of a broadcast, a concat, a conv
input. The copy works in three steps:

- It drops size-1 axes and merges adjacent axes that both operands step through as one,
  so most views shrink to two or three axes.
- It copies the innermost two axes as one block. Rows run through `memcpy` when both
  inner strides are 1, through `fill_n` when the source stride is 0 (broadcast), and
  through a strided loop otherwise.
- Copies of 64K elements or more split the outer blocks over the default thread pool.

The old loop handled one innermost row per callback on one thread. A nearest-2×
upsample (`[64,64,16,1,16,1]` broadcast to `[64,64,16,2,16,2]`, then reshaped) has
2-element rows, so that cost about 4 ns an element. `tensor_test` checks the result
element by element against the views' strides, for broadcast, permuted, sliced and
transposed views.

Measured on the U-Net graphs at batch 64 and 4 threads, per run:

| graph | step | before (ms) | after (ms) |
|---|---|---|---|
| torch_unet_b64 | reshape | 8.2 | 1.7 |
| torch_unet_b64 | concat | 4.7 | 2.7 |
| tf_unet_b64 | reshape | 7.5 | 1.6 |
| tf_unet_b64 | concat | 9.0 | 4.2 |

## Recurrence: one loop per step

A step of an unrolled LSTM is a product of the state by a wide weight, two adds, and the
gate arithmetic. As separate nodes each costs a pass over memory and, with threads, a
parallel loop. `matmul_fusion` and `cell_fusion` merge them:

- `GemmPackedB` takes addends (a row and a full matrix) and several products. A tile of C
  accumulates `h V + x W`, adds the bias, and stores once.
- The projection `U = X W + b` of the whole sequence, which exporters hoist out of the
  loop, sinks back into the steps. `U` is 16 MB at batch 64 and was read once per step.
- A cell runs the product and the gates in one loop over ranges of hidden units. A task
  computes its units of all four gates into a buffer in its own cache, then their part of
  the next state. Only the state crosses cores. `ParallelForPinned` gives a task the same
  thread at every step, so its share of the weight stays in that core's L2.
- With few rows per thread, splitting the batch makes every core read the whole weight
  from L2, which takes longer than the arithmetic. `SplittingPays` compares the two.

An earlier attempt (2026-10-24) at the first and third of these showed nothing at batch 64
and 4 threads. The product then ran unpacked and dominated the step.

| LSTM, best run, ms | b1 1T | b8 1T | b64 1T | b1 4T | b8 4T | b64 4T |
|---|---|---|---|---|---|---|
| before | 1.03 | 2.78 | 20.3 | 0.60 | 1.54 | 5.7 |
| after | 1.03 | 2.61 | 19.4 | 0.45 | 1.00 | 5.2 |

## Example: is this machine using its fast kernels?

A chat that feels slow is usually a build without `--config=opt` or an older instruction set. Time
the same prompt with the kernels capped:

```sh
bazel build --config=opt //examples/rml_chat:rml-chat
for isa in avx512 avx2 none; do
  echo "== $isa"
  RML_X86_ISA=$isa .bazel/bin/examples/rml_chat/rml-chat models/gguf/Qwen3-0.6B-Q8_0.gguf \
      --temp 0 --max-tokens 64 --prompt "Name three uses for a paper clip. /no_think" 2>&1 | grep tok/s
done
```

On a 2.1 GHz Xeon the replies came at 67, 53 and 19 tok/s, and the prompt at 359, 226 and 32. If
`avx2` and `none` match, the CPU has no AVX2. To time the kernels by themselves, and to
test a change on the path of an older CPU:

```sh
bazel run --config=opt //rml/quant:dot_benchmark -- --benchmark_filter=PanelDots
bazel test --config=opt --test_env=RML_X86_ISA=avx2 //rml/quant/... //rml/llm/...
```

## Planned (Phase 5)

- **Accelerate comparison.** `cblas_sgemm` in the GEMM benchmark on macOS only.
- **`smmla` GEMV.** Two weight rows against two activation rows per instruction for
  prefill (ARMv8.6 i8mm, M2 and later).

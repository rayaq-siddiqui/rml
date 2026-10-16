# Kernels

One section per kernel: what it computes, its scalar reference, the tiling and
register budget, the test that ties it to the reference, and measured speed. Numbers
are from `bazel run --config=opt //rml/<module>:<name>_benchmark`; the machine is stated
with each table because the development container (Linux x86_64) is not the target
(Apple Silicon).

## GEMM — `rml/linalg/gemm.h`

`C = alpha * A B + beta * C` on f32. Operands are `MatrixView`s with a row and a column
stride, so `A^T` is a view with swapped strides and costs no copy.

**Reference: `GemmRef`.** The textbook triple loop, accumulating each dot product in
`double`. It is slow on purpose: it is the ground truth, and the double accumulator
makes its result close enough to exact that tolerances on faster kernels reflect only
their own rounding.

**Packed micro-kernel: `Gemm`.** The Goto/BLIS scheme, written once in GCC/Clang
vector extensions (`float __attribute__((vector_size(16)))`), which lower to SSE on
x86-64 and NEON on Apple Silicon.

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
  (256 x 12 floats, 12 KB) sits in L1 while the micro-kernel sweeps the A block.
- Work is split over (96-row block, 192-column chunk) pairs, and each pair owns disjoint
  tiles of C. A worker repacks A only when its row block changes. B is packed once per
  k slice, in parallel over column chunks.
- `alpha` and `beta` are applied when a tile is stored: `beta` on the first k slice
  (never reading C when it is 0), and plain accumulation on later slices.

**Test:** `gemm_test` compares `Gemm` with `GemmRef` over these cases:

- shapes from 1 x 1 x 1 to 200 x 401 x 257, ragged against every panel and block
  size, including k = 1;
- empty dimensions and every transpose combination;
- non-trivial `alpha` and `beta`;
- a padded `ldc`, whose padding must be left untouched;
- 1–8 threads.

The tolerance is an absolute `4e-6 * (k + 1)` for inputs in [-1, 1], because f32
accumulation error grows with k. The suite also runs under ASan, UBSan and TSan. The
8 x 12 NEON tile is compiled and tested only in CI on `macos-14`.

| Linux x86_64 container (4 cores), GCC 13 `-O3`, SSE2 | 1 thread | 4 threads |
|---|---|---|
| `GemmRef` 256³ | 1.6 GFLOP/s | — |
| `Gemm` 64³ | 20.3 GFLOP/s | 20.4 GFLOP/s |
| `Gemm` 256³ | 22.3 GFLOP/s | 35.9 GFLOP/s |
| `Gemm` 1024³ | 20.1 GFLOP/s | 61.7 GFLOP/s |

The axpy baseline this replaced ran at 8–10 GFLOP/s on one thread and 29 GFLOP/s on four
for 1024³.

## Planned (Phase 5)

- **Accelerate comparison.** `cblas_sgemm` in the GEMM benchmark on macOS only.
- **Quantized GEMV.** Activations quantized to int8 per 32-block on the fly; Q8_0 /
  Q4_0 weights dotted with `sdot` (or `smmla` for two rows at a time), scales applied per
  block in f32. Exact-integer tests against the scalar block dot product.
- **Attention.** Tiled online softmax over the KV cache (causal and sliding window,
  GQA by sharing a KV head across its query group, f16 KV).
- **Fusions.** RMSNorm + quantize, SwiGLU, in-place RoPE, residual add.

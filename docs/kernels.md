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

**Portable baseline: `Gemm`.**

- If B's columns are strided (a transposed view), B is first packed to a contiguous
  `k x n` buffer so the inner loop is always unit stride.
- C is computed in tiles of 4 rows x 256 columns (4 KB, resident in L1). For each tile,
  B is walked one row at a time over a 256-deep k block; each B row segment is loaded
  once and applied to the 4 rows of the C tile with an axpy (`y += a * x`) over the
  segment. The axpy takes `__restrict` pointers so the compiler vectorizes it without an
  overlap check.
- Registers hold only the broadcast A element and the axpy's vector temporaries. There
  is no register tiling yet; that is the Phase 5 micro-kernel.
- Row tiles are split across the thread pool with a grain of about 64K multiply-adds,
  so small products stay on one thread.

**Test:** `gemm_test` compares `Gemm` with `GemmRef` over shapes from 1 x 1 x 1 to
128 x 96 x 513, empty dimensions, every transpose combination, non-trivial `alpha` and
`beta`, padded `ldc` (padding must be untouched) and 1–8 threads. Tolerance is
`4e-6 * (k + 1)` absolute for inputs in [-1, 1]: f32 accumulation error grows with k.

| Linux x86_64 container, GCC 13 `-O3` | 1 thread | 4 threads |
|---|---|---|
| `GemmRef` 256³ | 1.6 GFLOP/s | — |
| `Gemm` 64³ | 10.0 GFLOP/s | 7.0 GFLOP/s |
| `Gemm` 256³ | 9.7 GFLOP/s | 24.4 GFLOP/s |
| `Gemm` 1024³ | 8.3 GFLOP/s | 28.8 GFLOP/s |

GCC's `-O2` does not vectorize the axpy (its "very cheap" cost model skips loops with an
unknown trip count), which costs 4x; hence `--config=opt` builds at `-O3`.

## Planned (Phase 5)

- **NEON f32 GEMM.** Pack A into `MR`-row panels and B into `NR`-column panels; an
  `MR x NR` micro-kernel keeps the C block in registers (8 x 12 floats = 24 of the 32
  NEON q-registers, plus A and B operands) and does `fmla` by lane. Compared against
  `cblas_sgemm` from Accelerate in the benchmark only.
- **Quantized GEMV.** Activations quantized to int8 per 32-block on the fly; Q8_0 /
  Q4_0 weights dotted with `sdot` (or `smmla` for two rows at a time), scales applied per
  block in f32. Exact-integer tests against the scalar block dot product.
- **Attention.** Tiled online softmax over the KV cache (causal and sliding window,
  GQA by sharing a KV head across its query group, f16 KV).
- **Fusions.** RMSNorm + quantize, SwiGLU, in-place RoPE, residual add.

#include "rml/linalg/gemm.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/thread_pool.h"

namespace rml::linalg {
namespace {

void CheckShapes(const MatrixView& a, const MatrixView& b, std::int64_t ldc) {
  RML_CHECK(a.cols == b.rows, "gemm: inner dimensions do not match");
  RML_CHECK(ldc >= b.cols, "gemm: ldc is smaller than the number of columns of C");
}

void ScaleRow(float* c_row, std::int64_t n, float beta) {
  if (beta == 0.0f) {
    std::fill(c_row, c_row + n, 0.0f);
  } else if (beta != 1.0f) {
    for (std::int64_t j = 0; j < n; ++j) c_row[j] *= beta;
  }
}

}  // namespace

void GemmRef(MatrixView a, MatrixView b, float* c, std::int64_t ldc, float alpha, float beta) {
  CheckShapes(a, b, ldc);
  for (std::int64_t i = 0; i < a.rows; ++i) {
    for (std::int64_t j = 0; j < b.cols; ++j) {
      double sum = 0.0;
      for (std::int64_t p = 0; p < a.cols; ++p) {
        sum += static_cast<double>(a(i, p)) * static_cast<double>(b(p, j));
      }
      float& out = c[i * ldc + j];
      const float scaled = alpha * static_cast<float>(sum);
      out = beta == 0.0f ? scaled : scaled + beta * out;
    }
  }
}

// Tiling (the Goto/BLIS scheme). C is cut into kMc x kNc blocks and k into
// kKc slices. For each slice, a block of A is packed into kMr-row panels and a
// block of B into kNr-column panels, both laid out in the order the
// micro-kernel reads them, zero-padded at the edges, so the inner loop streams
// two contiguous buffers whatever the operands' strides. The micro-kernel keeps
// a kMr x kNr tile of C in registers as kMr * kNr / 4 four-float vectors and
// updates it with one rank-1 product per step of k: kNr / 4 loads of B, kMr
// broadcasts of A.
//
// Register budget: 16 vector registers on SSE (x86-64 baseline) fit a 6 x 8
// tile (12 accumulators, 2 B vectors, 1 broadcast). NEON has 32, which fit
// 8 x 12 (24 accumulators, 3 B vectors, 1-2 broadcasts) and halve the loads per
// multiply-add. The packed A block (kMc x kKc, 96 KB) stays in L2 and one B
// panel (kKc x kNr, at most 12 KB) in L1 while the micro-kernel sweeps A.
//
// Work is split over (row block, column chunk) pairs; each owns disjoint tiles
// of C, so threads never synchronize. A pair packs its own A block, which
// costs 1/kNc of its multiply-adds.
namespace {

using Vec4 = float __attribute__((vector_size(16)));

#if defined(__aarch64__)
constexpr std::int64_t kMr = 8;
constexpr std::int64_t kNr = 12;
#else
constexpr std::int64_t kMr = 6;
constexpr std::int64_t kNr = 8;
#endif
constexpr std::int64_t kNv = kNr / 4;
constexpr std::int64_t kMc = 96;
constexpr std::int64_t kKc = 256;
constexpr std::int64_t kNc = 192;
static_assert(kMc % kMr == 0 && kNc % kNr == 0 && kNr % 4 == 0);

Vec4 Load4(const float* p) {
  Vec4 v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

// acc[kMr][kNr] = sum over p of a[p][i] * b[p][j], for packed panels a (kc x
// kMr) and b (kc x kNr).
void MicroKernel(std::int64_t kc, const float* __restrict a, const float* __restrict b,
                 float* __restrict acc) {
  Vec4 c[kMr][kNv] = {};
  for (std::int64_t p = 0; p < kc; ++p) {
    Vec4 bv[kNv];
#pragma GCC unroll 4
    for (std::int64_t v = 0; v < kNv; ++v) bv[v] = Load4(b + v * 4);
#pragma GCC unroll 8
    for (std::int64_t i = 0; i < kMr; ++i) {
      const float ai = a[i];
#pragma GCC unroll 4
      for (std::int64_t v = 0; v < kNv; ++v) c[i][v] += ai * bv[v];
    }
    a += kMr;
    b += kNr;
  }
  std::memcpy(acc, c, sizeof(c));
}

// Rows [i0, i0 + mc) and depth [p0, p0 + kc) of A as panels of kMr rows,
// each stored k-major: panel[p * kMr + i].
void PackA(const MatrixView& a, std::int64_t i0, std::int64_t mc, std::int64_t p0, std::int64_t kc,
           float* out) {
  for (std::int64_t ir = 0; ir < mc; ir += kMr) {
    const std::int64_t rows = std::min(kMr, mc - ir);
    for (std::int64_t p = 0; p < kc; ++p) {
      for (std::int64_t i = 0; i < kMr; ++i) {
        *out++ = i < rows ? a(i0 + ir + i, p0 + p) : 0.0f;
      }
    }
  }
}

// Columns [j0, j0 + nc) and depth [p0, p0 + kc) of B as panels of kNr
// columns: panel[p * kNr + j].
void PackB(const MatrixView& b, std::int64_t p0, std::int64_t kc, std::int64_t j0, std::int64_t nc,
           float* out) {
  for (std::int64_t jr = 0; jr < nc; jr += kNr) {
    const std::int64_t cols = std::min(kNr, nc - jr);
    for (std::int64_t p = 0; p < kc; ++p) {
      const std::int64_t row = p0 + p;
      if (cols == kNr && b.col_stride == 1) {
        std::memcpy(out, b.data + row * b.row_stride + j0 + jr, sizeof(float) * kNr);
        out += kNr;
        continue;
      }
      for (std::int64_t j = 0; j < kNr; ++j) {
        *out++ = j < cols ? b(row, j0 + jr + j) : 0.0f;
      }
    }
  }
}

// Writes a rows x cols corner of `acc` into C: alpha * acc, plus beta * C on
// the first k slice, plus C on later ones.
void StoreTile(const float* acc, std::int64_t rows, std::int64_t cols, float* c, std::int64_t ldc,
               float alpha, float beta, bool first_slice) {
  for (std::int64_t i = 0; i < rows; ++i) {
    float* c_row = c + i * ldc;
    const float* acc_row = acc + i * kNr;
    if (!first_slice) {
      for (std::int64_t j = 0; j < cols; ++j) c_row[j] += alpha * acc_row[j];
    } else if (beta == 0.0f) {
      for (std::int64_t j = 0; j < cols; ++j) c_row[j] = alpha * acc_row[j];
    } else {
      for (std::int64_t j = 0; j < cols; ++j) c_row[j] = alpha * acc_row[j] + beta * c_row[j];
    }
  }
}

}  // namespace

void Gemm(MatrixView a, MatrixView b, float* c, std::int64_t ldc, float alpha, float beta,
          ThreadPool& pool) {
  CheckShapes(a, b, ldc);
  const std::int64_t m = a.rows;
  const std::int64_t n = b.cols;
  const std::int64_t k = a.cols;
  if (m == 0 || n == 0) return;
  if (k == 0) {
    for (std::int64_t i = 0; i < m; ++i) ScaleRow(c + i * ldc, n, beta);
    return;
  }

  const std::int64_t row_blocks = (m + kMc - 1) / kMc;
  const std::int64_t col_chunks = (n + kNc - 1) / kNc;
  const std::int64_t padded_n = col_chunks * kNc;
  std::vector<float> packed_b(static_cast<std::size_t>(std::min(k, kKc) * padded_n));
  for (std::int64_t p0 = 0; p0 < k; p0 += kKc) {
    const std::int64_t kc = std::min(kKc, k - p0);
    pool.ParallelFor(0, col_chunks, 1, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t chunk = begin; chunk < end; ++chunk) {
        const std::int64_t j0 = chunk * kNc;
        PackB(b, p0, kc, j0, std::min(kNc, n - j0), packed_b.data() + j0 * kc);
      }
    });
    // About 64K multiply-adds per unit of work keeps small products serial.
    const std::int64_t unit_flops = std::min(kMc, m) * std::min(kNc, n) * kc;
    const std::int64_t grain = std::max<std::int64_t>(1, (std::int64_t{1} << 16) / unit_flops);
    pool.ParallelFor(0, row_blocks * col_chunks, grain, [&](std::int64_t begin, std::int64_t end) {
      alignas(64) float packed_a[kMc * kKc];
      alignas(64) float acc[kMr * kNr];
      std::int64_t packed_block = -1;
      for (std::int64_t unit = begin; unit < end; ++unit) {
        const std::int64_t block = unit / col_chunks;
        const std::int64_t chunk = unit % col_chunks;
        const std::int64_t i0 = block * kMc;
        const std::int64_t mc = std::min(kMc, m - i0);
        if (block != packed_block) {
          PackA(a, i0, mc, p0, kc, packed_a);
          packed_block = block;
        }
        const std::int64_t j0 = chunk * kNc;
        const std::int64_t nc = std::min(kNc, n - j0);
        for (std::int64_t jr = 0; jr < nc; jr += kNr) {
          const float* b_panel = packed_b.data() + (j0 + jr) * kc;
          for (std::int64_t ir = 0; ir < mc; ir += kMr) {
            MicroKernel(kc, packed_a + ir * kc, b_panel, acc);
            StoreTile(acc, std::min(kMr, mc - ir), std::min(kNr, nc - jr),
                      c + (i0 + ir) * ldc + j0 + jr, ldc, alpha, beta, p0 == 0);
          }
        }
      }
    });
  }
}

}  // namespace rml::linalg

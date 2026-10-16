#include "rml/linalg/gemm.h"

#include <algorithm>
#include <cstdint>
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

// y += alpha * x. The restrict qualifiers tell the compiler a row of C never
// aliases a row of B, so it vectorizes without a runtime overlap check.
void Axpy(float alpha, const float* __restrict x, float* __restrict y, std::int64_t n) {
  for (std::int64_t j = 0; j < n; ++j) y[j] += alpha * x[j];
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

// Tiling: C is computed in tiles of kRowTile rows by kColBlock columns (4 KB,
// resident in L1). For each tile, B is walked one row at a time over a
// kKBlock-deep block; each B row segment is loaded once and applied to all
// kRowTile rows of the C tile with an axpy, a unit-stride loop the compiler
// vectorizes. Registers hold only the broadcast A element and the axpy's vector
// temporaries. This is the portable baseline; the register-tiled micro-kernel
// with packed panels is Phase 5. B is packed to a contiguous k x n buffer first
// if its columns are strided (a transposed view), so the inner loop is always
// unit stride. Row tiles are split across threads; each thread writes disjoint
// rows of C, so no synchronization is needed.
void Gemm(MatrixView a, MatrixView b, float* c, std::int64_t ldc, float alpha, float beta,
          ThreadPool& pool) {
  CheckShapes(a, b, ldc);
  constexpr std::int64_t kRowTile = 4;
  constexpr std::int64_t kColBlock = 256;
  constexpr std::int64_t kKBlock = 256;
  const std::int64_t m = a.rows;
  const std::int64_t n = b.cols;
  const std::int64_t k = a.cols;
  if (m == 0 || n == 0) return;

  std::vector<float> packed;
  if (b.col_stride != 1 && k > 0) {
    packed.resize(static_cast<std::size_t>(k * n));
    for (std::int64_t p = 0; p < k; ++p) {
      for (std::int64_t j = 0; j < n; ++j) packed[static_cast<std::size_t>(p * n + j)] = b(p, j);
    }
    b = RowMajor(packed.data(), k, n, n);
  }

  const std::int64_t tiles = (m + kRowTile - 1) / kRowTile;
  // Aim for roughly 64K multiply-adds per chunk so small products stay serial.
  const std::int64_t flops_per_tile = std::max<std::int64_t>(1, kRowTile * n * k);
  const std::int64_t grain = std::max<std::int64_t>(1, (std::int64_t{1} << 16) / flops_per_tile);

  pool.ParallelFor(0, tiles, grain, [&](std::int64_t tile_begin, std::int64_t tile_end) {
    for (std::int64_t tile = tile_begin; tile < tile_end; ++tile) {
      const std::int64_t i0 = tile * kRowTile;
      const std::int64_t rows = std::min(kRowTile, m - i0);
      for (std::int64_t r = 0; r < rows; ++r) ScaleRow(c + (i0 + r) * ldc, n, beta);
      for (std::int64_t j0 = 0; j0 < n; j0 += kColBlock) {
        const std::int64_t cols = std::min(kColBlock, n - j0);
        for (std::int64_t p0 = 0; p0 < k; p0 += kKBlock) {
          const std::int64_t p1 = std::min(k, p0 + kKBlock);
          for (std::int64_t p = p0; p < p1; ++p) {
            const float* b_row = b.data + p * b.row_stride + j0;
            for (std::int64_t r = 0; r < rows; ++r) {
              Axpy(alpha * a(i0 + r, p), b_row, c + (i0 + r) * ldc + j0, cols);
            }
          }
        }
      }
    }
  });
}

}  // namespace rml::linalg

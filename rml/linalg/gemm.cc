#include "rml/linalg/gemm.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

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
// kKc slices. For each slice, a block of A is packed into Mr-row panels and a
// block of B into Nr-column panels, both laid out in the order the
// micro-kernel reads them, zero-padded at the edges, so the inner loop streams
// two contiguous buffers whatever the operands' strides. The micro-kernel keeps
// an Mr x Nr tile of C in vector registers and updates it with one rank-1
// product per step of k: Nr / width loads of B and Mr broadcasts of A.
//
// Micro-kernels and their register budgets (Mr x Nr, vectors of `width`):
//   Portable (GCC vector extensions, 4 floats): 6 x 8 on x86-64's 16 SSE
//     registers (12 accumulators, 2 B, 1 broadcast); 8 x 12 on NEON's 32
//     (24 accumulators, 3 B, 1-2 broadcasts).
//   AVX2 + FMA (8 floats): 6 x 16, 12 accumulators of the 16 ymm registers,
//     2 B vectors, 1 broadcast: two FMAs per broadcast, the Haswell shape.
//   AVX-512 (16 floats): 12 x 32, 24 accumulators of the 32 zmm registers,
//     2 B vectors, 1 broadcast; 768 flops per k step from 14 loads.
// The x86 kernels are compiled with target attributes and chosen at run time
// from what the CPU reports, so the baseline build still runs everywhere.
//
// Cache budget: the packed A block (kMc x kKc = 96 KB) stays in L2 and one B
// panel (kKc x Nr, at most 32 KB) in L1 while the micro-kernel sweeps A.
//
// Work is split over (row block, column chunk) pairs; each owns disjoint tiles
// of C, so threads never synchronize. A pair packs its own A block, which
// costs 1/kNc of its multiply-adds. A single-row A (a matrix-vector product,
// the decode step of every layer) skips packing and streams B row by row.
namespace {

constexpr std::int64_t kMc = 96;
constexpr std::int64_t kKc = 256;
constexpr std::int64_t kNc = 192;
constexpr std::int64_t kSmallM = 32;  // Few rows: see SmallM below.

// Waking the pool's workers costs tens of microseconds, so each parallel task
// gets at least about a million multiply-adds (some tens of microseconds on
// one core) and smaller products run on the calling thread. Products of few
// rows take a 16x smaller task: they are bound by the bandwidth of
// reading B, and each core's cache adds its own (an LSTM step with B = 1 MB
// runs 1.7x faster on 4 threads than on 1). Packing threads only for a B
// panel of at least kParallelPackElements.
constexpr std::int64_t kMinTaskMacs = std::int64_t{1} << 20;
constexpr std::int64_t kMinStreamTaskMacs = std::int64_t{1} << 16;
constexpr std::int64_t kParallelPackElements = std::int64_t{1} << 18;

// The addends of the tile of C that starts at row i and column j.
GemmAddends AddendsAt(const GemmAddends& all, std::int64_t i, std::int64_t j) {
  return {all.row != nullptr ? all.row + j : nullptr,
          all.full != nullptr ? all.full + i * all.full_stride + j : nullptr, all.full_stride};
}

using Vec4 = float __attribute__((vector_size(16)));

Vec4 Load4(const float* p) {
  Vec4 v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

struct PortableKernel {
#if defined(__aarch64__)
  static constexpr std::int64_t kMr = 8;
  static constexpr std::int64_t kNr = 12;
#else
  static constexpr std::int64_t kMr = 6;
  static constexpr std::int64_t kNr = 8;
#endif
  static constexpr std::int64_t kNv = kNr / 4;

  // acc[kMr][kNr] = sum over p of a[p][i] * b[p][j], for packed panels a (kc x
  // kMr) and b (kc x kNr). Only the first `rows` x `cols` are needed; a kernel
  // may compute the rest too.
  static void Run(std::int64_t kc, const float* __restrict a, const float* __restrict b,
                  float* __restrict acc, std::int64_t /*rows*/, std::int64_t /*cols*/) {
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
};

#if defined(__x86_64__)
struct Avx2Kernel {
  static constexpr std::int64_t kMr = 6;
  static constexpr std::int64_t kNr = 16;

  __attribute__((target("avx2,fma"))) static void Run(std::int64_t kc, const float* __restrict a,
                                                      const float* __restrict b,
                                                      float* __restrict acc, std::int64_t /*rows*/,
                                                      std::int64_t /*cols*/) {
    __m256 c[kMr][2];
#pragma GCC unroll 6
    for (std::int64_t i = 0; i < kMr; ++i) c[i][0] = c[i][1] = _mm256_setzero_ps();
    for (std::int64_t p = 0; p < kc; ++p) {
      const __m256 b0 = _mm256_loadu_ps(b);
      const __m256 b1 = _mm256_loadu_ps(b + 8);
#pragma GCC unroll 6
      for (std::int64_t i = 0; i < kMr; ++i) {
        const __m256 ai = _mm256_broadcast_ss(a + i);
        c[i][0] = _mm256_fmadd_ps(ai, b0, c[i][0]);
        c[i][1] = _mm256_fmadd_ps(ai, b1, c[i][1]);
      }
      a += kMr;
      b += kNr;
    }
#pragma GCC unroll 6
    for (std::int64_t i = 0; i < kMr; ++i) {
      _mm256_storeu_ps(acc + i * kNr, c[i][0]);
      _mm256_storeu_ps(acc + i * kNr + 8, c[i][1]);
    }
  }
};

struct Avx512Kernel {
  static constexpr std::int64_t kMr = 12;
  static constexpr std::int64_t kNr = 32;

  // The tile's first R rows and V vectors of columns, from the same panels.
  template <int R, int V>
  __attribute__((target("avx512f"))) static void Tile(std::int64_t kc, const float* __restrict a,
                                                      const float* __restrict b,
                                                      float* __restrict acc) {
    __m512 c[R][V];
#pragma GCC unroll 12
    for (int i = 0; i < R; ++i) {
#pragma GCC unroll 2
      for (int v = 0; v < V; ++v) c[i][v] = _mm512_setzero_ps();
    }
    for (std::int64_t p = 0; p < kc; ++p) {
      __m512 bv[V];
#pragma GCC unroll 2
      for (int v = 0; v < V; ++v) bv[v] = _mm512_loadu_ps(b + 16 * v);
#pragma GCC unroll 12
      for (int i = 0; i < R; ++i) {
        const __m512 ai = _mm512_set1_ps(a[i]);
#pragma GCC unroll 2
        for (int v = 0; v < V; ++v) c[i][v] = _mm512_fmadd_ps(ai, bv[v], c[i][v]);
      }
      a += kMr;
      b += kNr;
    }
#pragma GCC unroll 12
    for (int i = 0; i < R; ++i) {
#pragma GCC unroll 2
      for (int v = 0; v < V; ++v) _mm512_storeu_ps(acc + i * kNr + 16 * v, c[i][v]);
    }
  }

  // A tile at the edge of C computes only what it needs: 64 rows are five
  // full tiles and one of 4 rows, which would otherwise cost as much as 12.
  static void Run(std::int64_t kc, const float* __restrict a, const float* __restrict b,
                  float* __restrict acc, std::int64_t rows, std::int64_t cols) {
    using TileFn =
        void (*)(std::int64_t, const float* __restrict, const float* __restrict, float* __restrict);
    static constexpr auto kTiles = []<int... I>(std::integer_sequence<int, I...>) {
      return std::array<TileFn, sizeof...(I)>{&Tile<I / 2 + 1, I % 2 + 1>...};
    }(std::make_integer_sequence<int, 2 * kMr>{});
    kTiles[static_cast<std::size_t>(2 * (rows - 1) + (cols > 16 ? 1 : 0))](kc, a, b, acc);
  }
};
#endif

#if defined(__x86_64__)
// Packs `rows` <= 12 contiguous rows of A, `stride` floats apart, as one
// 12-row panel: a 16 x 16 transpose per 16 steps of k (the missing rows are
// zero), storing 12 floats of each result. Element by element, packing A costs
// a quarter to a half as much as the product itself when B has only 64-128
// columns.
__attribute__((target("avx512f"))) void PackPanelAvx512(const float* a, std::int64_t stride,
                                                        std::int64_t rows, std::int64_t kc,
                                                        float* out) {
  constexpr std::int64_t kMr = Avx512Kernel::kMr;
  constexpr __mmask16 kRowMask = (1u << kMr) - 1u;
  for (std::int64_t p = 0; p < kc; p += 16) {
    const std::int64_t cols = std::min<std::int64_t>(16, kc - p);
    const auto col_mask = static_cast<__mmask16>((1u << cols) - 1u);
    __m512 r[16];
    for (std::int64_t i = 0; i < 16; ++i) {
      r[i] = i < rows ? _mm512_maskz_loadu_ps(col_mask, a + i * stride + p) : _mm512_setzero_ps();
    }
    // Transpose 4 x 4 blocks within each 128-bit lane, then the lanes.
    __m512 t[16];
#pragma GCC unroll 4
    for (int g = 0; g < 16; g += 4) {
      const __m512d lo01 = _mm512_castps_pd(_mm512_unpacklo_ps(r[g], r[g + 1]));
      const __m512d hi01 = _mm512_castps_pd(_mm512_unpackhi_ps(r[g], r[g + 1]));
      const __m512d lo23 = _mm512_castps_pd(_mm512_unpacklo_ps(r[g + 2], r[g + 3]));
      const __m512d hi23 = _mm512_castps_pd(_mm512_unpackhi_ps(r[g + 2], r[g + 3]));
      t[g] = _mm512_castpd_ps(_mm512_unpacklo_pd(lo01, lo23));
      t[g + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(lo01, lo23));
      t[g + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(hi01, hi23));
      t[g + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(hi01, hi23));
    }
    __m512 y[16];
#pragma GCC unroll 4
    for (int q = 0; q < 4; ++q) {
      const __m512 even_lo = _mm512_shuffle_f32x4(t[q], t[4 + q], 0x88);
      const __m512 odd_lo = _mm512_shuffle_f32x4(t[q], t[4 + q], 0xdd);
      const __m512 even_hi = _mm512_shuffle_f32x4(t[8 + q], t[12 + q], 0x88);
      const __m512 odd_hi = _mm512_shuffle_f32x4(t[8 + q], t[12 + q], 0xdd);
      y[q] = _mm512_shuffle_f32x4(even_lo, even_hi, 0x88);
      y[4 + q] = _mm512_shuffle_f32x4(odd_lo, odd_hi, 0x88);
      y[8 + q] = _mm512_shuffle_f32x4(even_lo, even_hi, 0xdd);
      y[12 + q] = _mm512_shuffle_f32x4(odd_lo, odd_hi, 0xdd);
    }
    for (std::int64_t q = 0; q < cols; ++q) {
      _mm512_mask_storeu_ps(out + (p + q) * kMr, kRowMask, y[q]);
    }
  }
}
#endif

// The rows the panel starting at row `ir` of an mc-row block of A covers: kMr,
// except that a remainder of less than half a tile shares its rows with the
// tile before it. 16 rows run as 8 + 8 rather than 12 + 4, since a 4-row tile
// loads B's panel again for a third of the work.
template <class Kernel>
std::int64_t PanelRows(std::int64_t mc, std::int64_t ir) {
  constexpr std::int64_t kMr = Kernel::kMr;
  const std::int64_t left = mc - ir;
  const std::int64_t tiles = std::max<std::int64_t>(1, (left + kMr - 1) / kMr);
  return (left + tiles - 1) / tiles;
}

// Rows [i0, i0 + mc) and depth [p0, p0 + kc) of A as panels of Kernel::kMr
// rows, each stored k-major: panel[p * kMr + i].
template <class Kernel>
void PackA(const MatrixView& a, std::int64_t i0, std::int64_t mc, std::int64_t p0, std::int64_t kc,
           float* out) {
  constexpr std::int64_t kMr = Kernel::kMr;
  for (std::int64_t ir = 0, rows = 0; ir < mc; ir += rows) {
    rows = PanelRows<Kernel>(mc, ir);
#if defined(__x86_64__)
    if constexpr (std::is_same_v<Kernel, Avx512Kernel>) {
      if (a.col_stride == 1) {
        PackPanelAvx512(a.data + (i0 + ir) * a.row_stride + p0, a.row_stride, rows, kc, out);
        out += kMr * kc;
        continue;
      }
    }
#endif
    for (std::int64_t p = 0; p < kc; ++p) {
      for (std::int64_t i = 0; i < kMr; ++i) {
        *out++ = i < rows ? a(i0 + ir + i, p0 + p) : 0.0f;
      }
    }
  }
}

// Columns [j0, j0 + nc) and depth [p0, p0 + kc) of B as panels of kNr
// columns: panel[p * kNr + j].
template <std::int64_t kNr>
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

#if defined(__x86_64__)
// StoreTile for the AVX-512 kernel's 32-column tiles, masked at the edge.
__attribute__((target("avx512f"))) void StoreTileAvx512(const float* acc, std::int64_t rows,
                                                        std::int64_t cols, float* c,
                                                        std::int64_t ldc, float alpha, float beta,
                                                        bool first_slice, const float* bias,
                                                        const GemmAddends& addends) {
  static_assert(Avx512Kernel::kNr == 32);
  const std::uint32_t mask = cols >= 32 ? ~0u : (1u << cols) - 1u;
  const auto lo = static_cast<__mmask16>(mask & 0xffffu);
  const auto hi = static_cast<__mmask16>(mask >> 16);
  const __m512 va = _mm512_set1_ps(alpha);
  const __m512 vb = _mm512_set1_ps(first_slice ? beta : 1.0f);
  const bool overwrite = first_slice && beta == 0.0f;
  for (std::int64_t i = 0; i < rows; ++i) {
    float* c_row = c + i * ldc;
    __m512 y0 = _mm512_mul_ps(va, _mm512_load_ps(acc + i * 32));
    __m512 y1 = _mm512_mul_ps(va, _mm512_load_ps(acc + i * 32 + 16));
    if (bias != nullptr) {
      const __m512 b = _mm512_set1_ps(bias[i]);
      y0 = _mm512_add_ps(y0, b);
      y1 = _mm512_add_ps(y1, b);
    }
    if (addends.row != nullptr) {
      y0 = _mm512_add_ps(y0, _mm512_maskz_loadu_ps(lo, addends.row));
      y1 = _mm512_add_ps(y1, _mm512_maskz_loadu_ps(hi, addends.row + 16));
    }
    if (addends.full != nullptr) {
      const float* full = addends.full + i * addends.full_stride;
      y0 = _mm512_add_ps(y0, _mm512_maskz_loadu_ps(lo, full));
      y1 = _mm512_add_ps(y1, _mm512_maskz_loadu_ps(hi, full + 16));
    }
    if (!overwrite) {
      y0 = _mm512_fmadd_ps(vb, _mm512_maskz_loadu_ps(lo, c_row), y0);
      y1 = _mm512_fmadd_ps(vb, _mm512_maskz_loadu_ps(hi, c_row + 16), y1);
    }
    _mm512_mask_storeu_ps(c_row, lo, y0);
    _mm512_mask_storeu_ps(c_row + 16, hi, y1);
  }
}
#endif

// Writes a rows x cols corner of `acc` (row stride kNr) into C: alpha * acc,
// plus beta * C on the first k slice, plus C on later ones, plus bias[i] in row
// i when given.
template <class Kernel>
void StoreTile(const float* acc, std::int64_t rows, std::int64_t cols, float* c, std::int64_t ldc,
               float alpha, float beta, bool first_slice, const float* bias = nullptr,
               [[maybe_unused]] const GemmAddends& addends = {}) {
#if defined(__x86_64__)
  if constexpr (std::is_same_v<Kernel, Avx512Kernel>) {
    StoreTileAvx512(acc, rows, cols, c, ldc, alpha, beta, first_slice, bias, addends);
    return;
  }
#endif
  RML_DCHECK(addends.row == nullptr && addends.full == nullptr);
  for (std::int64_t i = 0; i < rows; ++i) {
    float* c_row = c + i * ldc;
    const float* acc_row = acc + i * Kernel::kNr;
    if (!first_slice) {
      for (std::int64_t j = 0; j < cols; ++j) c_row[j] += alpha * acc_row[j];
    } else if (beta == 0.0f) {
      for (std::int64_t j = 0; j < cols; ++j) c_row[j] = alpha * acc_row[j];
    } else {
      for (std::int64_t j = 0; j < cols; ++j) c_row[j] = alpha * acc_row[j] + beta * c_row[j];
    }
    if (bias != nullptr) {
      for (std::int64_t j = 0; j < cols; ++j) c_row[j] += bias[i];
    }
  }
}

// A tile of C is usually out of cache, a miss per line at the store; fetch it
// while the kernel computes.
void PrefetchTile(const float* c, std::int64_t ldc, std::int64_t rows, std::int64_t cols) {
  for (std::int64_t i = 0; i < rows; ++i) {
    for (std::int64_t j = 0; j < cols; j += 16) __builtin_prefetch(c + i * ldc + j, 1);
    __builtin_prefetch(c + i * ldc + cols - 1, 1);
  }
}

// A packed for Kernel: for each k slice starting at p0, its panels of kMr rows
// at offset p0 * padded_m, as Blocked packs them.
template <class Kernel>
std::vector<float> PackAllA(const MatrixView& a) {
  const std::int64_t padded_m = (a.rows + Kernel::kMr - 1) / Kernel::kMr * Kernel::kMr;
  std::vector<float> out(static_cast<std::size_t>(padded_m * a.cols));
  for (std::int64_t p0 = 0; p0 < a.cols; p0 += PackedA::kDepth) {
    PackA<Kernel>(a, 0, a.rows, p0, std::min(PackedA::kDepth, a.cols - p0),
                  out.data() + p0 * padded_m);
  }
  return out;
}

#if defined(__x86_64__)
// The first R rows of the AVX-512 tile against a scattered panel. The register
// budget is the packed kernel's; the two B vectors are loaded through the
// offset table, masked so that nothing past a run is read.
template <int R, bool kFull>
__attribute__((target("avx512f"))) void ScatteredTile(std::int64_t kc, const float* __restrict a,
                                                      const ScatteredPanel& panel,
                                                      const std::int64_t* offsets, std::int64_t row,
                                                      std::int64_t ldc, const float* bias,
                                                      bool first_slice) {
  const auto lo = static_cast<__mmask16>((1u << panel.cols[0]) - 1u);
  const auto hi = static_cast<__mmask16>((1u << panel.cols[1]) - 1u);
  const float* base0 = panel.base[0];
  const float* base1 = panel.base[1];
  float* c0 = panel.c[0] + row * ldc;
  float* c1 = panel.c[1] + row * ldc;
  for (int i = 0; i < R; ++i) {
    __builtin_prefetch(c0 + i * ldc, 1);
    __builtin_prefetch(c1 + i * ldc, 1);
  }
  __m512 acc[R][2];
#pragma GCC unroll 12
  for (int i = 0; i < R; ++i) acc[i][0] = acc[i][1] = _mm512_setzero_ps();
  for (std::int64_t p = 0; p < kc; ++p) {
    // Masks only where a run is short: GCC reloads them every step, on a port
    // the FMAs need.
    const __m512 b0 =
        kFull ? _mm512_loadu_ps(base0 + offsets[p]) : _mm512_maskz_loadu_ps(lo, base0 + offsets[p]);
    const __m512 b1 =
        kFull ? _mm512_loadu_ps(base1 + offsets[p]) : _mm512_maskz_loadu_ps(hi, base1 + offsets[p]);
#pragma GCC unroll 12
    for (int i = 0; i < R; ++i) {
      const __m512 ai = _mm512_set1_ps(a[i]);
      acc[i][0] = _mm512_fmadd_ps(ai, b0, acc[i][0]);
      acc[i][1] = _mm512_fmadd_ps(ai, b1, acc[i][1]);
    }
    a += Avx512Kernel::kMr;
  }
#pragma GCC unroll 12
  for (int i = 0; i < R; ++i) {
    __m512 y0 = acc[i][0];
    __m512 y1 = acc[i][1];
    if (!first_slice) {
      y0 = _mm512_add_ps(y0, _mm512_maskz_loadu_ps(lo, c0 + i * ldc));
      y1 = _mm512_add_ps(y1, _mm512_maskz_loadu_ps(hi, c1 + i * ldc));
    } else if (bias != nullptr) {
      const __m512 b = _mm512_set1_ps(bias[row + i]);
      y0 = _mm512_add_ps(y0, b);
      y1 = _mm512_add_ps(y1, b);
    }
    _mm512_mask_storeu_ps(c0 + i * ldc, lo, y0);
    _mm512_mask_storeu_ps(c1 + i * ldc, hi, y1);
  }
}
#endif

template <class Kernel>
void PanelProduct(const PackedA& a, std::int64_t p0, const float* panel, std::int64_t cols,
                  float* c, std::int64_t ldc, const float* bias) {
  constexpr std::int64_t kMr = Kernel::kMr;
  const std::int64_t m = a.rows();
  const std::int64_t kc = std::min(PackedA::kDepth, a.cols() - p0);
  const float* packed = a.data() + p0 * ((m + kMr - 1) / kMr * kMr);
  alignas(64) float acc[kMr * Kernel::kNr];
  for (std::int64_t ir = 0, rows = 0; ir < m; ir += rows, packed += kMr * kc) {
    rows = PanelRows<Kernel>(m, ir);
    float* tile = c + ir * ldc;
    PrefetchTile(tile, ldc, rows, cols);
    Kernel::Run(kc, packed, panel, acc, rows, cols);
    StoreTile<Kernel>(acc, rows, cols, tile, ldc, 1.0f, 0.0f, p0 == 0,
                      p0 == 0 && bias != nullptr ? bias + ir : nullptr);
  }
}

// B packed for Kernel: for each k slice starting at p0, its panels of
// `padded_n` columns at offset p0 * padded_n, as Blocked packs them.
template <class Kernel>
std::vector<float> PackAllB(const MatrixView& b) {
  const std::int64_t n = b.cols;
  const std::int64_t k = b.rows;
  const std::int64_t col_chunks = (n + kNc - 1) / kNc;
  const std::int64_t padded_n = col_chunks * kNc;
  std::vector<float> out(static_cast<std::size_t>(k * padded_n));
  for (std::int64_t p0 = 0; p0 < k; p0 += kKc) {
    const std::int64_t kc = std::min(kKc, k - p0);
    float* slice = out.data() + p0 * padded_n;
    for (std::int64_t j0 = 0; j0 < n; j0 += kNc) {
      PackB<Kernel::kNr>(b, p0, kc, j0, std::min(kNc, n - j0), slice + j0 * kc);
    }
  }
  return out;
}

// The width, in Nr-column panels, of the column chunk one task computes.
// B's packed panels are contiguous, so a task's chunk need not match the kNc
// chunks B was packed in. With many tasks, kNc keeps a chunk's B in L2. With
// few, a fixed width leaves threads idle: m = 64, n = 1024 is six kNc chunks
// on four threads, two rounds for 5.3 chunks of work. So when there are fewer
// than four tasks per thread, take the width (up to 4 kNc) whose slowest
// thread computes the fewest panels.
std::int64_t UnitColumns(std::int64_t row_blocks, std::int64_t panels, std::int64_t chunk_panels,
                         int threads) {
  if (threads <= 1 || row_blocks * ((panels + chunk_panels - 1) / chunk_panels) >= 4 * threads) {
    return chunk_panels;
  }
  std::int64_t best = chunk_panels;
  std::int64_t best_cost = std::numeric_limits<std::int64_t>::max();
  for (std::int64_t width = std::min(panels, 4 * chunk_panels); width >= 1; --width) {
    const std::int64_t chunks = (panels + width - 1) / width;
    const std::int64_t rounds = (row_blocks * chunks + threads - 1) / threads;
    const std::int64_t cost = rounds * width;
    if (cost < best_cost) {
      best = width;
      best_cost = cost;
    }
  }
  return best;
}

// `prepacked` is B packed by PackAllB<Kernel>, or null to pack it here.
template <class Kernel>
void Blocked(const MatrixView& a, const MatrixView& b, float* c, std::int64_t ldc, float alpha,
             float beta, ThreadPool& pool, const float* prepacked = nullptr,
             const GemmAddends& addends = {}) {
  constexpr std::int64_t kMr = Kernel::kMr;
  constexpr std::int64_t kNr = Kernel::kNr;
  static_assert(kMc % kMr == 0 && kNc % kNr == 0);
  const std::int64_t m = a.rows;
  const std::int64_t n = b.cols;
  const std::int64_t k = a.cols;
  const std::int64_t row_blocks = (m + kMc - 1) / kMc;
  const std::int64_t col_chunks = (n + kNc - 1) / kNc;
  const std::int64_t padded_n = col_chunks * kNc;
  const std::int64_t unit_n =
      UnitColumns(row_blocks, (n + kNr - 1) / kNr, kNc / kNr, pool.available_threads()) * kNr;
  const std::int64_t unit_chunks = (n + unit_n - 1) / unit_n;
  std::vector<float> own_b(
      prepacked != nullptr ? 0 : static_cast<std::size_t>(std::min(k, kKc) * padded_n));
  for (std::int64_t p0 = 0; p0 < k; p0 += kKc) {
    const std::int64_t kc = std::min(kKc, k - p0);
    const float* packed_b = prepacked != nullptr ? prepacked + p0 * padded_n : own_b.data();
    if (prepacked == nullptr) {
      // Packing is a copy: thread it only when B's panel is large.
      const std::int64_t pack_grain = kc * n >= kParallelPackElements ? 1 : col_chunks;
      pool.ParallelFor(0, col_chunks, pack_grain, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t chunk = begin; chunk < end; ++chunk) {
          const std::int64_t j0 = chunk * kNc;
          PackB<kNr>(b, p0, kc, j0, std::min(kNc, n - j0), own_b.data() + j0 * kc);
        }
      });
    }
    const std::int64_t unit_flops = std::min(kMc, m) * std::min(unit_n, n) * kc;
    const std::int64_t min_task = m <= kSmallM ? kMinStreamTaskMacs : kMinTaskMacs;
    const std::int64_t grain = std::max<std::int64_t>(1, min_task / unit_flops);
    pool.ParallelFor(0, row_blocks * unit_chunks, grain, [&](std::int64_t begin, std::int64_t end) {
      alignas(64) float packed_a[kMc * kKc];
      alignas(64) float acc[kMr * kNr];
      std::int64_t packed_block = -1;
      for (std::int64_t unit = begin; unit < end; ++unit) {
        const std::int64_t block = unit / unit_chunks;
        const std::int64_t chunk = unit % unit_chunks;
        const std::int64_t i0 = block * kMc;
        const std::int64_t mc = std::min(kMc, m - i0);
        if (block != packed_block) {
          PackA<Kernel>(a, i0, mc, p0, kc, packed_a);
          packed_block = block;
        }
        const std::int64_t j0 = chunk * unit_n;
        const std::int64_t nc = std::min(unit_n, n - j0);
        for (std::int64_t jr = 0; jr < nc; jr += kNr) {
          const float* b_panel = packed_b + (j0 + jr) * kc;
          const float* a_panel = packed_a;
          for (std::int64_t ir = 0, rows = 0; ir < mc; ir += rows, a_panel += kMr * kc) {
            rows = PanelRows<Kernel>(mc, ir);
            float* tile = c + (i0 + ir) * ldc + j0 + jr;
            const std::int64_t cols = std::min(kNr, nc - jr);
            PrefetchTile(tile, ldc, rows, cols);
            Kernel::Run(kc, a_panel, b_panel, acc, rows, cols);
            StoreTile<Kernel>(acc, rows, cols, tile, ldc, alpha, beta, p0 == 0, nullptr,
                              p0 == 0 ? AddendsAt(addends, i0 + ir, j0 + jr) : GemmAddends{});
          }
        }
      }
    });
  }
}

// y[j] += x * row[j] over a contiguous row; the compiler vectorizes it for
// whichever instruction set the caller's target allows.
#define RML_GEMV_AXPY_BODY \
  for (std::int64_t j = 0; j < n; ++j) y[j] += x * row[j];

void AxpyPortable(float x, const float* __restrict row, float* __restrict y, std::int64_t n) {
  RML_GEMV_AXPY_BODY
}
#if defined(__x86_64__)
__attribute__((target("avx2,fma"))) void AxpyAvx2(float x, const float* __restrict row,
                                                  float* __restrict y, std::int64_t n) {
  RML_GEMV_AXPY_BODY
}
__attribute__((target("avx512f"))) void AxpyAvx512(float x, const float* __restrict row,
                                                   float* __restrict y, std::int64_t n) {
  RML_GEMV_AXPY_BODY
}
#endif
#undef RML_GEMV_AXPY_BODY

using AxpyFn = void (*)(float, const float* __restrict, float* __restrict, std::int64_t);

// c = alpha * a b + beta c for a single-row a and a B with contiguous rows:
// each row of B is added into a chunk of c scaled by one element of a, so B
// is read once, in order, and nothing is packed.
void GemvRows(const MatrixView& a, const MatrixView& b, float* c, float alpha, float beta,
              AxpyFn axpy, ThreadPool& pool) {
  const std::int64_t n = b.cols;
  const std::int64_t k = a.cols;
  // Long chunks stream B rows best; split finer only to give every thread
  // work. At most 4 KB of c per task, so it stays in L1.
  constexpr std::int64_t kMaxChunk = 1024;
  const std::int64_t want =
      pool.available_threads() == 1 ? 1 : 2 * std::int64_t{pool.available_threads()};
  const std::int64_t chunk_size =
      std::clamp<std::int64_t>((n + want - 1) / want, 256, kMaxChunk) & ~std::int64_t{15};
  const std::int64_t chunks = (n + chunk_size - 1) / chunk_size;
  const std::int64_t grain = std::max<std::int64_t>(1, kMinStreamTaskMacs / (k * chunk_size));
  pool.ParallelFor(0, chunks, grain, [&](std::int64_t begin, std::int64_t end) {
    alignas(64) float y[kMaxChunk];
    for (std::int64_t chunk = begin; chunk < end; ++chunk) {
      const std::int64_t j0 = chunk * chunk_size;
      const std::int64_t width = std::min(chunk_size, n - j0);
      std::fill(y, y + width, 0.0f);
      for (std::int64_t p = 0; p < k; ++p) {
        axpy(a(0, p), b.data + p * b.row_stride + j0, y, width);
      }
      float* out = c + j0;
      for (std::int64_t j = 0; j < width; ++j) {
        out[j] = beta == 0.0f ? alpha * y[j] : alpha * y[j] + beta * out[j];
      }
    }
  });
}

// --- Few rows of A: stream B instead of packing it ---------------------------
//
// For m <= kSmallM the Goto driver's packing of B (k n copies) costs about as
// much as the m k n multiply-adds, so these kernels read B where it lies. A
// tile of R rows and V vectors of columns of C stays in registers; for each p
// the V vectors of row p of B are loaded once and multiplied into all R rows
// by a broadcast of a(i, p). So B is read once per R rows, in row order, and
// nothing is copied.
//
// AVX-512: R <= 8, V = 3 (48 columns): 24 accumulators + 3 B vectors + one
// broadcast = 28 of the 32 zmm registers. AVX2: R <= 4, V = 3 (24 columns):
// 12 + 3 + 1 = 16 ymm registers. Partial column tiles use masked loads and
// stores, so there is no scalar tail.

// With B already packed there is no copy to save, and the packed kernel reads
// it faster than the streaming one reads B in place, down to about a dozen rows.
constexpr std::int64_t kPackedMinRows = 12;
constexpr std::int64_t kPackedMinRowsAvx512 = 1;
#if defined(__x86_64__)
constexpr std::int64_t kPrefetchRows = 8;
#endif

void StoreScaled(float* out, std::int64_t width, const float* acc, float alpha, float beta) {
  for (std::int64_t j = 0; j < width; ++j) {
    out[j] = beta == 0.0f ? alpha * acc[j] : alpha * acc[j] + beta * out[j];
  }
}

// Portable: R rows by 64 columns accumulated in memory; the compiler
// vectorizes the inner loop for the baseline instruction set.
template <int R>
void SmallTilePortable(const MatrixView& a, std::int64_t i0, const MatrixView& b, std::int64_t j0,
                       std::int64_t width, float* c, std::int64_t ldc, float alpha, float beta) {
  constexpr std::int64_t kW = 64;
  float acc[R][kW] = {};
  for (std::int64_t p = 0; p < a.cols; ++p) {
    const float* row = b.data + p * b.row_stride + j0;
    for (int i = 0; i < R; ++i) {
      const float x = a(i0 + i, p);
      for (std::int64_t j = 0; j < width; ++j) acc[i][j] += x * row[j];
    }
  }
  for (int i = 0; i < R; ++i) StoreScaled(c + (i0 + i) * ldc + j0, width, acc[i], alpha, beta);
}

#if defined(__x86_64__)
template <int R>
__attribute__((target("avx512f"))) void SmallTileAvx512(const MatrixView& a, std::int64_t i0,
                                                        const MatrixView& b, std::int64_t j0,
                                                        std::int64_t width, float* c,
                                                        std::int64_t ldc, float alpha, float beta) {
  constexpr int kV = 3;
  __mmask16 mask[kV];
  for (int v = 0; v < kV; ++v) {
    const auto left = static_cast<unsigned>(std::clamp<std::int64_t>(width - 16 * v, 0, 16));
    mask[v] = static_cast<__mmask16>((1u << left) - 1u);
  }
  __m512 acc[R][kV];
#pragma GCC unroll 8
  for (int i = 0; i < R; ++i) {
#pragma GCC unroll 3
    for (int v = 0; v < kV; ++v) acc[i][v] = _mm512_setzero_ps();
  }
  const float* row = b.data + j0;
  for (std::int64_t p = 0; p < a.cols; ++p, row += b.row_stride) {
    // Each step of k reads a new row of B, usually in a new page, where the
    // hardware prefetchers stop; fetch the rows kPrefetchRows ahead by hand.
    const float* ahead = row + kPrefetchRows * b.row_stride;
    _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(ahead + 16), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(ahead + 32), _MM_HINT_T0);
    const __m512 b0 = _mm512_maskz_loadu_ps(mask[0], row);
    const __m512 b1 = _mm512_maskz_loadu_ps(mask[1], row + 16);
    const __m512 b2 = _mm512_maskz_loadu_ps(mask[2], row + 32);
#pragma GCC unroll 8
    for (int i = 0; i < R; ++i) {
      const __m512 x = _mm512_set1_ps(a(i0 + i, p));
      acc[i][0] = _mm512_fmadd_ps(x, b0, acc[i][0]);
      acc[i][1] = _mm512_fmadd_ps(x, b1, acc[i][1]);
      acc[i][2] = _mm512_fmadd_ps(x, b2, acc[i][2]);
    }
  }
  const __m512 va = _mm512_set1_ps(alpha);
  const __m512 vb = _mm512_set1_ps(beta);
#pragma GCC unroll 8
  for (int i = 0; i < R; ++i) {
    float* out = c + (i0 + i) * ldc + j0;
#pragma GCC unroll 3
    for (int v = 0; v < kV; ++v) {
      __m512 y = _mm512_mul_ps(va, acc[i][v]);
      if (beta != 0.0f) y = _mm512_fmadd_ps(vb, _mm512_maskz_loadu_ps(mask[v], out + 16 * v), y);
      _mm512_mask_storeu_ps(out + 16 * v, mask[v], y);
    }
  }
}

template <int R>
__attribute__((target("avx2,fma"))) void SmallTileAvx2(const MatrixView& a, std::int64_t i0,
                                                       const MatrixView& b, std::int64_t j0,
                                                       std::int64_t width, float* c,
                                                       std::int64_t ldc, float alpha, float beta) {
  constexpr int kV = 3;
  const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256i mask[kV];
  for (int v = 0; v < kV; ++v) {
    const auto left = static_cast<int>(std::clamp<std::int64_t>(width - 8 * v, 0, 8));
    mask[v] = _mm256_cmpgt_epi32(_mm256_set1_epi32(left), lanes);
  }
  __m256 acc[R][kV];
#pragma GCC unroll 4
  for (int i = 0; i < R; ++i) {
#pragma GCC unroll 3
    for (int v = 0; v < kV; ++v) acc[i][v] = _mm256_setzero_ps();
  }
  const float* row = b.data + j0;
  for (std::int64_t p = 0; p < a.cols; ++p, row += b.row_stride) {
    const float* ahead = row + kPrefetchRows * b.row_stride;
    _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(ahead + 16), _MM_HINT_T0);
    const __m256 b0 = _mm256_maskload_ps(row, mask[0]);
    const __m256 b1 = _mm256_maskload_ps(row + 8, mask[1]);
    const __m256 b2 = _mm256_maskload_ps(row + 16, mask[2]);
#pragma GCC unroll 4
    for (int i = 0; i < R; ++i) {
      const __m256 x = _mm256_set1_ps(a(i0 + i, p));
      acc[i][0] = _mm256_fmadd_ps(x, b0, acc[i][0]);
      acc[i][1] = _mm256_fmadd_ps(x, b1, acc[i][1]);
      acc[i][2] = _mm256_fmadd_ps(x, b2, acc[i][2]);
    }
  }
  const __m256 va = _mm256_set1_ps(alpha);
  const __m256 vb = _mm256_set1_ps(beta);
#pragma GCC unroll 4
  for (int i = 0; i < R; ++i) {
    float* out = c + (i0 + i) * ldc + j0;
#pragma GCC unroll 3
    for (int v = 0; v < kV; ++v) {
      __m256 y = _mm256_mul_ps(va, acc[i][v]);
      if (beta != 0.0f) y = _mm256_fmadd_ps(vb, _mm256_maskload_ps(out + 8 * v, mask[v]), y);
      _mm256_maskstore_ps(out + 8 * v, mask[v], y);
    }
  }
}
#endif

using SmallTileFn = void (*)(const MatrixView&, std::int64_t, const MatrixView&, std::int64_t,
                             std::int64_t, float*, std::int64_t, float, float);

#define RML_SMALL_TILES(name) \
  { name<1>, name<2>, name<3>, name<4>, name<5>, name<6>, name<7>, name<8> }

// C = alpha A B + beta C for m <= kSmallM and B with contiguous rows, in
// tiles of up to `tile_rows` rows by `tile_cols` columns. tiles[r - 1] handles
// r rows.
void SmallM(const MatrixView& a, const MatrixView& b, float* c, std::int64_t ldc, float alpha,
            float beta, ThreadPool& pool, std::int64_t tile_rows, std::int64_t tile_cols,
            const SmallTileFn* tiles) {
  const std::int64_t m = a.rows;
  const std::int64_t n = b.cols;
  const std::int64_t k = a.cols;
  const std::int64_t row_tiles = (m + tile_rows - 1) / tile_rows;
  const std::int64_t col_tiles = (n + tile_cols - 1) / tile_cols;
  const std::int64_t grain =
      std::max<std::int64_t>(1, kMinStreamTaskMacs / (tile_rows * tile_cols * k));
  // Row tiles vary fastest, so the row tiles sharing a column panel of B run
  // back to back while it is in cache.
  pool.ParallelFor(0, row_tiles * col_tiles, grain, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t unit = begin; unit < end; ++unit) {
      const std::int64_t i0 = (unit % row_tiles) * tile_rows;
      const std::int64_t j0 = (unit / row_tiles) * tile_cols;
      const std::int64_t rows = std::min(tile_rows, m - i0);
      tiles[rows - 1](a, i0, b, j0, std::min(tile_cols, n - j0), c, ldc, alpha, beta);
    }
  });
}

#if defined(__x86_64__)
// --- A read in place ---------------------------------------------------------
//
// Packing A costs a copy per kNc columns of C, which narrow products cannot
// spread and few-row ones do not need. These tiles broadcast A from where it
// lies, R rows `lda` apart, and read B either packed or, when it is narrow
// enough to sit in cache at a short row stride, in place as well.
//
// B comes in panels of 32 columns: vector v of step p is at b + p * b_step +
// v / 2 * b_panel + v % 2 * 16. Register budget: R * V <= 24 accumulators, V
// B vectors, one broadcast. Two FMA ports of latency 4 need 8 accumulators to
// stay busy, so few rows take more columns: two panels (V = 4) for R <= 6 and
// four (V = 8) for R <= 2.
constexpr std::int64_t kInPlacePrefetch = 16;  // Steps of k.

// One depth slice of one A B, at a tile's columns and its block's first row.
struct InPlaceSlice {
  std::int64_t kc;
  const float* a;
  std::int64_t lda;
  const float* b;
  std::int64_t b_step, b_panel;
};

// Accumulates the slices, then stores once.
struct InPlaceTile {
  const InPlaceSlice* slices;
  int num_slices;
  std::int64_t row;  // Of A, within the block.
  std::int64_t cols;
  float* c;
  std::int64_t ldc;
  float alpha, beta;    // beta is 1 after the first store.
  GemmAddends addends;  // Empty after the first.
};

// kFull: B's vectors may all be read whole, whatever `cols` is. Masks are kept
// out of that loop because GCC reloads them every step, on an FMA port.
template <int R, int V, bool kFull>
__attribute__((target("avx512f"))) void RunInPlaceTile(const InPlaceTile& t) {
  __mmask16 mask[V];
  for (int v = 0; v < V; ++v) {
    const auto left = static_cast<unsigned>(std::clamp<std::int64_t>(t.cols - 16 * v, 0, 16));
    mask[v] = static_cast<__mmask16>((1u << left) - 1u);
  }
  __m512 acc[R][V];
#pragma GCC unroll 12
  for (int i = 0; i < R; ++i) {
#pragma GCC unroll 8
    for (int v = 0; v < V; ++v) acc[i][v] = _mm512_setzero_ps();
  }
  for (int n = 0; n < t.num_slices; ++n) {
    const InPlaceSlice& slice = t.slices[n];
    // Rows in threes off a few base pointers, so every broadcast is a plain
    // memory operand.
    const float* a[(R + 2) / 3];
    for (int g = 0; g < (R + 2) / 3; ++g) a[g] = slice.a + (t.row + 3 * g) * slice.lda;
    const std::int64_t lda = slice.lda;
    const float* b = slice.b;
    for (std::int64_t p = 0; p < slice.kc; ++p) {
      __m512 bv[V];
#pragma GCC unroll 8
      for (int v = 0; v < V; ++v) {
        const float* from = b + v / 2 * slice.b_panel + v % 2 * 16;
        bv[v] = kFull ? _mm512_loadu_ps(from) : _mm512_maskz_loadu_ps(mask[v], from);
      }
#pragma GCC unroll 12
      for (int i = 0; i < R; ++i) {
        const __m512 x = _mm512_set1_ps(a[i / 3][i % 3 * lda + p]);
#pragma GCC unroll 8
        for (int v = 0; v < V; ++v) acc[i][v] = _mm512_fmadd_ps(x, bv[v], acc[i][v]);
      }
      // The weights stream from L2, faster than the hardware prefetchers fetch.
#pragma GCC unroll 8
      for (int v = 0; v < V; ++v) {
        const float* ahead =
            b + kInPlacePrefetch * slice.b_step + v / 2 * slice.b_panel + v % 2 * 16;
        _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
      }
      b += slice.b_step;
    }
  }
  const __m512 va = _mm512_set1_ps(t.alpha);
  const __m512 vb = _mm512_set1_ps(t.beta);
#pragma GCC unroll 12
  for (int i = 0; i < R; ++i) {
    float* out = t.c + i * t.ldc;
#pragma GCC unroll 8
    for (int v = 0; v < V; ++v) {
      __m512 y = _mm512_mul_ps(va, acc[i][v]);
      if (t.addends.row != nullptr) {
        y = _mm512_add_ps(y, _mm512_maskz_loadu_ps(mask[v], t.addends.row + 16 * v));
      }
      if (t.addends.full != nullptr) {
        const float* full = t.addends.full + i * t.addends.full_stride;
        y = _mm512_add_ps(y, _mm512_maskz_loadu_ps(mask[v], full + 16 * v));
      }
      if (t.beta != 0.0f) {
        y = _mm512_fmadd_ps(vb, _mm512_maskz_loadu_ps(mask[v], out + 16 * v), y);
      }
      _mm512_mask_storeu_ps(out + 16 * v, mask[v], y);
    }
  }
}

struct InPlaceTerm {
  MatrixView a;
  MatrixView b;
  const float* packed_b;  // B packed by PackAllB, or null to read B in place.
};

// Columns [first_col, first_col + n) of C = alpha (sum of A B over terms) + beta
// C + addends, with each A in place. c and the addends start at first_col.
void AInPlace(std::span<const InPlaceTerm> terms, std::int64_t first_col, std::int64_t n, float* c,
              std::int64_t ldc, float alpha, float beta, ThreadPool& pool,
              const GemmAddends& addends = {}) {
  using TileFn = void (*)(const InPlaceTile&);
  constexpr int kMr = Avx512Kernel::kMr;
  constexpr std::int64_t kNr = Avx512Kernel::kNr;
  // tiles[full][q][r - 1]: r rows by 16 << q columns, null where registers run
  // out.
  static constexpr auto kTiles = []<bool... kFull>(std::integer_sequence<bool, kFull...>) {
    const auto shapes = []<bool kF, int... I>(std::integer_sequence<int, I...>) {
      return std::array<std::array<TileFn, kMr>, 4>{{
          {&RunInPlaceTile<I + 1, 1, kF>...},
          {&RunInPlaceTile<I + 1, 2, kF>...},
          {(I < 6 ? &RunInPlaceTile<std::min(I + 1, 6), 4, kF> : nullptr)...},
          {(I < 2 ? &RunInPlaceTile<std::min(I + 1, 2), 8, kF> : nullptr)...},
      }};
    };
    return std::array {
      shapes.template operator()<kFull>(std::make_integer_sequence<int, kMr>{})...
    };
  }(std::integer_sequence<bool, false, true>{});
  const std::int64_t m = terms[0].a.rows, all_cols = terms[0].b.cols;
  std::int64_t total_k = 0;
  bool all_packed = true;
  for (const InPlaceTerm& term : terms) {
    total_k += term.a.cols;
    all_packed = all_packed && term.packed_b != nullptr;
  }
  const std::int64_t padded_n = (all_cols + kNc - 1) / kNc * kNc;
  const std::int64_t unit_n = m <= 2 ? 4 * kNr : (m <= 6 ? 2 * kNr : kNr);
  const std::int64_t row_blocks = (m + kMc - 1) / kMc;
  const std::int64_t col_units = (n + unit_n - 1) / unit_n;
  const std::int64_t min_task = m <= kSmallM ? kMinStreamTaskMacs : kMinTaskMacs;
  const std::int64_t grain =
      std::max<std::int64_t>(1, min_task / (std::min(kMc, m) * std::min(unit_n, n) * total_k));
  pool.ParallelFor(0, row_blocks * col_units, grain, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t unit = begin; unit < end; ++unit) {
      const std::int64_t i0 = unit / col_units * kMc;
      const std::int64_t mc = std::min(kMc, m - i0);
      const std::int64_t j0 = unit % col_units * unit_n;
      const std::int64_t cols = std::min(unit_n, n - j0);
      const int width = cols > 64 ? 3 : (cols > 32 ? 2 : (cols > 16 ? 1 : 0));
      // Packed panels are padded to full width.
      const bool full = all_packed || cols == std::int64_t{16} << width;
      const auto& tiles = kTiles[full ? 1 : 0][static_cast<std::size_t>(width)];
      // Slices of up to kKc and a bit together: B's panels and the rows of A
      // that a tile reads must stay in L1 from one tile to the next.
      constexpr std::int64_t kMaxDepth = kKc + kKc / 4;
      constexpr int kMaxSlices = 4;
      std::array<InPlaceSlice, kMaxSlices> slices;
      InPlaceTile tile{slices.data(), 0, 0, cols, nullptr, ldc, alpha, beta, {}};
      std::int64_t depth = 0;
      bool stored = false;
      const auto flush = [&] {
        for (std::int64_t ir = 0, rows = 0; ir < mc; ir += rows) {
          rows = PanelRows<Avx512Kernel>(mc, ir);
          tile.row = ir;
          tile.c = c + (i0 + ir) * ldc + j0;
          if (!stored) tile.addends = AddendsAt(addends, i0 + ir, j0);
          tiles[static_cast<std::size_t>(rows - 1)](tile);
        }
        stored = true;
        tile.addends = {};
        tile.beta = 1.0f;
        tile.num_slices = 0;
        depth = 0;
      };
      for (const auto& [a, b, packed_b] : terms) {
        for (std::int64_t p0 = 0; p0 < a.cols; p0 += kKc) {
          const std::int64_t kc = std::min(kKc, a.cols - p0);
          if (tile.num_slices == kMaxSlices || (tile.num_slices > 0 && depth + kc > kMaxDepth)) {
            flush();
          }
          InPlaceSlice& slice = slices[static_cast<std::size_t>(tile.num_slices++)];
          depth += kc;
          slice.kc = kc;
          slice.a = a.data + i0 * a.row_stride + p0;
          slice.lda = a.row_stride;
          if (packed_b != nullptr) {
            slice.b = packed_b + p0 * padded_n + (first_col + j0) * kc;
            slice.b_step = kNr;
            slice.b_panel = kNr * kc;
          } else {
            slice.b = b.data + p0 * b.row_stride + first_col + j0;
            slice.b_step = b.row_stride;
            slice.b_panel = kNr;
          }
        }
      }
      flush();
    }
  });
}

// Columns of B up to which an unpacked product reads both sides in place.
constexpr std::int64_t kInPlaceCols = 128;
constexpr std::int64_t kInPlaceStride = 512;  // And its longest row stride.
#endif

}  // namespace

namespace internal {

bool GemmKernelSupported(GemmKernel kernel) {
  switch (kernel) {
    case GemmKernel::kAuto:
    case GemmKernel::kPortable:
      return true;
#if defined(__x86_64__)
    case GemmKernel::kAvx2:
      return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    case GemmKernel::kAvx512:
      return __builtin_cpu_supports("avx512f");
#else
    case GemmKernel::kAvx2:
    case GemmKernel::kAvx512:
      return false;
#endif
  }
  return false;
}

GemmKernel BestGemmKernel() {
  static const GemmKernel best = [] {
    if (GemmKernelSupported(GemmKernel::kAvx512)) return GemmKernel::kAvx512;
    if (GemmKernelSupported(GemmKernel::kAvx2)) return GemmKernel::kAvx2;
    return GemmKernel::kPortable;
  }();
  return best;
}

void GemmWithKernel(GemmKernel kernel, MatrixView a, MatrixView b, float* c, std::int64_t ldc,
                    float alpha, float beta, ThreadPool& pool) {
  CheckShapes(a, b, ldc);
  if (kernel == GemmKernel::kAuto) kernel = BestGemmKernel();
  RML_CHECK(GemmKernelSupported(kernel), "gemm: this CPU cannot run the requested kernel");
  const std::int64_t m = a.rows;
  const std::int64_t n = b.cols;
  const std::int64_t k = a.cols;
  if (m == 0 || n == 0) return;
  if (k == 0) {
    for (std::int64_t i = 0; i < m; ++i) ScaleRow(c + i * ldc, n, beta);
    return;
  }
  if (m == 1 && b.col_stride == 1) {
    AxpyFn axpy = AxpyPortable;
#if defined(__x86_64__)
    if (kernel == GemmKernel::kAvx2) axpy = AxpyAvx2;
    if (kernel == GemmKernel::kAvx512) axpy = AxpyAvx512;
#endif
    GemvRows(a, b, c, alpha, beta, axpy, pool);
    return;
  }
  if (m <= kSmallM && b.col_stride == 1) {
#if defined(__x86_64__)
    static constexpr SmallTileFn kAvx512Tiles[] = RML_SMALL_TILES(SmallTileAvx512);
    static constexpr SmallTileFn kAvx2Tiles[] = {SmallTileAvx2<1>, SmallTileAvx2<2>,
                                                 SmallTileAvx2<3>, SmallTileAvx2<4>};
    if (kernel == GemmKernel::kAvx512)
      return SmallM(a, b, c, ldc, alpha, beta, pool, 8, 48, kAvx512Tiles);
    if (kernel == GemmKernel::kAvx2)
      return SmallM(a, b, c, ldc, alpha, beta, pool, 4, 24, kAvx2Tiles);
#endif
    static constexpr SmallTileFn kPortableTiles[] = RML_SMALL_TILES(SmallTilePortable);
    return SmallM(a, b, c, ldc, alpha, beta, pool, 8, 64, kPortableTiles);
  }
#if defined(__x86_64__)
  if (kernel == GemmKernel::kAvx512 && n <= kInPlaceCols && a.col_stride == 1 &&
      b.col_stride == 1 && b.row_stride <= kInPlaceStride) {
    const InPlaceTerm term{a, b, nullptr};
    return AInPlace({&term, 1}, 0, term.b.cols, c, ldc, alpha, beta, pool);
  }
#endif
  switch (kernel) {
#if defined(__x86_64__)
    case GemmKernel::kAvx512:
      return Blocked<Avx512Kernel>(a, b, c, ldc, alpha, beta, pool);
    case GemmKernel::kAvx2:
      return Blocked<Avx2Kernel>(a, b, c, ldc, alpha, beta, pool);
#endif
    default:
      return Blocked<PortableKernel>(a, b, c, ldc, alpha, beta, pool);
  }
}

#undef RML_SMALL_TILES

}  // namespace internal

void Gemm(MatrixView a, MatrixView b, float* c, std::int64_t ldc, float alpha, float beta,
          ThreadPool& pool) {
  internal::GemmWithKernel(internal::GemmKernel::kAuto, a, b, c, ldc, alpha, beta, pool);
}

bool GemmPacksB(std::int64_t rows) { return rows > kSmallM; }

bool PackedBPays(std::int64_t rows) {
  return rows >= (internal::BestGemmKernel() == internal::GemmKernel::kAvx512 ? kPackedMinRowsAvx512
                                                                              : kPackedMinRows);
}

PackedB::PackedB(MatrixView b) : PackedB(b, internal::BestGemmKernel()) {}

PackedB::PackedB(MatrixView b, internal::GemmKernel kernel) : b_(b), kernel_(kernel) {
  if (kernel_ == internal::GemmKernel::kAuto) kernel_ = internal::BestGemmKernel();
  RML_CHECK(internal::GemmKernelSupported(kernel_),
            "gemm: this CPU cannot run the requested kernel");
  switch (kernel_) {
#if defined(__x86_64__)
    case internal::GemmKernel::kAvx512:
      packed_ = PackAllB<Avx512Kernel>(b);
      break;
    case internal::GemmKernel::kAvx2:
      packed_ = PackAllB<Avx2Kernel>(b);
      break;
#endif
    default:
      packed_ = PackAllB<PortableKernel>(b);
  }
}

void GemmPackedB(MatrixView a, const PackedB& b, float* c, std::int64_t ldc, float alpha,
                 float beta, ThreadPool& pool) {
  const MatrixView bv = b.view();
  CheckShapes(a, bv, ldc);
  if (!PackedBPays(a.rows) || bv.cols == 0 || a.cols == 0) {
    internal::GemmWithKernel(b.kernel(), a, bv, c, ldc, alpha, beta, pool);
    return;
  }
  switch (b.kernel()) {
#if defined(__x86_64__)
    case internal::GemmKernel::kAvx512:
      if (a.col_stride == 1 && a.rows <= kSmallM) {
        const InPlaceTerm term{a, bv, b.data()};
        return AInPlace({&term, 1}, 0, term.b.cols, c, ldc, alpha, beta, pool);
      }
      return Blocked<Avx512Kernel>(a, bv, c, ldc, alpha, beta, pool, b.data());
    case internal::GemmKernel::kAvx2:
      return Blocked<Avx2Kernel>(a, bv, c, ldc, alpha, beta, pool, b.data());
#endif
    default:
      return Blocked<PortableKernel>(a, bv, c, ldc, alpha, beta, pool, b.data());
  }
}

void GemmPackedB(MatrixView a, const PackedB& b, float* c, std::int64_t ldc,
                 const GemmAddends& addends, ThreadPool& pool) {
  const MatrixView bv = b.view();
#if defined(__x86_64__)
  if (b.kernel() == internal::GemmKernel::kAvx512 && a.rows > 0 && a.cols > 0 && bv.cols > 0) {
    CheckShapes(a, bv, ldc);
    if (a.col_stride == 1 && a.rows <= kSmallM) {
      const InPlaceTerm term{a, bv, b.data()};
      return AInPlace({&term, 1}, 0, term.b.cols, c, ldc, 1.0f, 0.0f, pool, addends);
    }
    return Blocked<Avx512Kernel>(a, bv, c, ldc, 1.0f, 0.0f, pool, b.data(), addends);
  }
#endif
  GemmPackedB(a, b, c, ldc, 1.0f, 0.0f, pool);
  const std::int64_t grain =
      std::max<std::int64_t>(1, kMinTaskMacs / std::max<std::int64_t>(bv.cols, 1));
  pool.ParallelFor(0, a.rows, grain, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; ++i) {
      const GemmAddends at = AddendsAt(addends, i, 0);
      float* row = c + i * ldc;
      for (std::int64_t j = 0; at.row != nullptr && j < bv.cols; ++j) row[j] += at.row[j];
      for (std::int64_t j = 0; at.full != nullptr && j < bv.cols; ++j) row[j] += at.full[j];
    }
  });
}

void GemmPackedB(std::span<const GemmTerm> terms, float* c, std::int64_t ldc,
                 const GemmAddends& addends, ThreadPool& pool) {
  RML_CHECK(!terms.empty(), "gemm: no terms");
#if defined(__x86_64__)
  bool in_place = terms[0].a.rows > 0 && terms[0].a.rows <= kSmallM;
  std::vector<InPlaceTerm> tiled;
  for (const GemmTerm& term : terms) {
    CheckShapes(term.a, term.b->view(), ldc);
    RML_CHECK(term.a.rows == terms[0].a.rows && term.b->view().cols == terms[0].b->view().cols,
              "gemm: terms of different shapes");
    in_place = in_place && term.b->kernel() == internal::GemmKernel::kAvx512 &&
               term.a.col_stride == 1 && term.a.cols > 0 && term.b->view().cols > 0;
    tiled.push_back({term.a, term.b->view(), term.b->data()});
  }
  if (in_place) return AInPlace(tiled, 0, tiled[0].b.cols, c, ldc, 1.0f, 0.0f, pool, addends);
#endif
  GemmPackedB(terms[0].a, *terms[0].b, c, ldc, addends, pool);
  for (const GemmTerm& term : terms.subspan(1)) {
    GemmPackedB(term.a, *term.b, c, ldc, 1.0f, 1.0f, pool);
  }
}

bool SupportsColumns(const PackedB& b) { return b.kernel() == internal::GemmKernel::kAvx512; }

void GemmPackedBColumns(std::span<const GemmTerm> terms, std::int64_t first_col, std::int64_t cols,
                        float* c, std::int64_t ldc, const GemmAddends& addends) {
#if defined(__x86_64__)
  static_assert(kColumnUnit == Avx512Kernel::kNr);
  constexpr std::size_t kMaxTerms = 2;
  RML_CHECK(!terms.empty() && terms.size() <= kMaxTerms, "gemm: 1 or 2 terms");
  std::array<InPlaceTerm, kMaxTerms> in_place;
  for (std::size_t t = 0; t < terms.size(); ++t) {
    const MatrixView b = terms[t].b->view();
    RML_CHECK(SupportsColumns(*terms[t].b) && terms[t].a.col_stride == 1 &&
                  terms[t].a.cols == b.rows && terms[t].a.rows == terms[0].a.rows &&
                  first_col % kColumnUnit == 0 && first_col + cols <= b.cols,
              "gemm: columns out of range");
    in_place[t] = {terms[t].a, b, terms[t].b->data()};
  }
  static ThreadPool serial(1);
  AInPlace({in_place.data(), terms.size()}, first_col, cols, c, ldc, 1.0f, 0.0f, serial, addends);
#else
  (void)terms, (void)first_col, (void)cols, (void)c, (void)ldc, (void)addends;
  RML_CHECK(false, "gemm: no column kernel on this machine");
#endif
}

PackedA::PackedA(MatrixView a) : PackedA(a, internal::BestGemmKernel()) {}

PackedA::PackedA(MatrixView a, internal::GemmKernel kernel)
    : rows_(a.rows), cols_(a.cols), kernel_(kernel) {
  if (kernel_ == internal::GemmKernel::kAuto) kernel_ = internal::BestGemmKernel();
  RML_CHECK(internal::GemmKernelSupported(kernel_),
            "gemm: this CPU cannot run the requested kernel");
  switch (kernel_) {
#if defined(__x86_64__)
    case internal::GemmKernel::kAvx512:
      panel_cols_ = Avx512Kernel::kNr;
      packed_ = PackAllA<Avx512Kernel>(a);
      break;
    case internal::GemmKernel::kAvx2:
      panel_cols_ = Avx2Kernel::kNr;
      packed_ = PackAllA<Avx2Kernel>(a);
      break;
#endif
    default:
      panel_cols_ = PortableKernel::kNr;
      packed_ = PackAllA<PortableKernel>(a);
  }
}

void GemmPanel(const PackedA& a, std::int64_t p0, const float* panel, std::int64_t cols, float* c,
               std::int64_t ldc, const float* bias) {
  RML_DCHECK(p0 % PackedA::kDepth == 0 && p0 < a.cols() && cols <= a.panel_cols());
  switch (a.kernel()) {
#if defined(__x86_64__)
    case internal::GemmKernel::kAvx512:
      return PanelProduct<Avx512Kernel>(a, p0, panel, cols, c, ldc, bias);
    case internal::GemmKernel::kAvx2:
      return PanelProduct<Avx2Kernel>(a, p0, panel, cols, c, ldc, bias);
#endif
    default:
      return PanelProduct<PortableKernel>(a, p0, panel, cols, c, ldc, bias);
  }
}

bool ScatteredPanelSupported(const PackedA& a) {
  return a.kernel() == internal::GemmKernel::kAvx512;
}

void GemmScatteredPanel(const PackedA& a, std::int64_t p0, const ScatteredPanel& panel,
                        const std::int64_t* offsets, std::int64_t ldc, const float* bias) {
  RML_CHECK(ScatteredPanelSupported(a), "gemm: no scattered-panel kernel for this CPU");
#if defined(__x86_64__)
  using TileFn = void (*)(std::int64_t, const float* __restrict, const ScatteredPanel&,
                          const std::int64_t*, std::int64_t, std::int64_t, const float*, bool);
  static constexpr auto kTiles = []<int... I>(std::integer_sequence<int, I...>) {
    return std::array<std::array<TileFn, sizeof...(I)>, 2>{
        {{&ScatteredTile<I + 1, false>...}, {&ScatteredTile<I + 1, true>...}}};
  }(std::make_integer_sequence<int, Avx512Kernel::kMr>{});
  const std::size_t full = panel.cols[0] == 16 && panel.cols[1] == 16 ? 1 : 0;
  constexpr std::int64_t kMr = Avx512Kernel::kMr;
  const std::int64_t m = a.rows();
  const std::int64_t kc = std::min(PackedA::kDepth, a.cols() - p0);
  const float* packed = a.data() + p0 * ((m + kMr - 1) / kMr * kMr);
  for (std::int64_t ir = 0, rows = 0; ir < m; ir += rows, packed += kMr * kc) {
    rows = PanelRows<Avx512Kernel>(m, ir);
    kTiles[full][static_cast<std::size_t>(rows - 1)](kc, packed, panel, offsets, ir, ldc, bias,
                                                     p0 == 0);
  }
#else
  static_cast<void>(p0), static_cast<void>(panel), static_cast<void>(offsets);
  static_cast<void>(ldc), static_cast<void>(bias);
#endif
}

}  // namespace rml::linalg

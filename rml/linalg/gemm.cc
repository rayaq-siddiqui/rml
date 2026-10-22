#include "rml/linalg/gemm.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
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

// Waking the pool's workers costs tens of microseconds, so each parallel task
// gets at least about a million multiply-adds (some tens of microseconds on
// one core) and smaller products run on the calling thread. Packing threads
// only for a B panel of at least this many elements.
constexpr std::int64_t kMinTaskMacs = std::int64_t{1} << 20;
constexpr std::int64_t kParallelPackElements = std::int64_t{1} << 18;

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
  // kMr) and b (kc x kNr).
  static void Run(std::int64_t kc, const float* __restrict a, const float* __restrict b,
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
};

#if defined(__x86_64__)
struct Avx2Kernel {
  static constexpr std::int64_t kMr = 6;
  static constexpr std::int64_t kNr = 16;

  __attribute__((target("avx2,fma"))) static void Run(std::int64_t kc, const float* __restrict a,
                                                      const float* __restrict b,
                                                      float* __restrict acc) {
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

  __attribute__((target("avx512f"))) static void Run(std::int64_t kc, const float* __restrict a,
                                                     const float* __restrict b,
                                                     float* __restrict acc) {
    __m512 c[kMr][2];
#pragma GCC unroll 12
    for (std::int64_t i = 0; i < kMr; ++i) c[i][0] = c[i][1] = _mm512_setzero_ps();
    for (std::int64_t p = 0; p < kc; ++p) {
      const __m512 b0 = _mm512_loadu_ps(b);
      const __m512 b1 = _mm512_loadu_ps(b + 16);
#pragma GCC unroll 12
      for (std::int64_t i = 0; i < kMr; ++i) {
        const __m512 ai = _mm512_set1_ps(a[i]);
        c[i][0] = _mm512_fmadd_ps(ai, b0, c[i][0]);
        c[i][1] = _mm512_fmadd_ps(ai, b1, c[i][1]);
      }
      a += kMr;
      b += kNr;
    }
#pragma GCC unroll 12
    for (std::int64_t i = 0; i < kMr; ++i) {
      _mm512_storeu_ps(acc + i * kNr, c[i][0]);
      _mm512_storeu_ps(acc + i * kNr + 16, c[i][1]);
    }
  }
};
#endif

// Rows [i0, i0 + mc) and depth [p0, p0 + kc) of A as panels of kMr rows,
// each stored k-major: panel[p * kMr + i].
template <std::int64_t kMr>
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

// Writes a rows x cols corner of `acc` (row stride kNr) into C: alpha * acc,
// plus beta * C on the first k slice, plus C on later ones.
template <std::int64_t kNr>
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

template <class Kernel>
void Blocked(const MatrixView& a, const MatrixView& b, float* c, std::int64_t ldc, float alpha,
             float beta, ThreadPool& pool) {
  constexpr std::int64_t kMr = Kernel::kMr;
  constexpr std::int64_t kNr = Kernel::kNr;
  static_assert(kMc % kMr == 0 && kNc % kNr == 0);
  const std::int64_t m = a.rows;
  const std::int64_t n = b.cols;
  const std::int64_t k = a.cols;
  const std::int64_t row_blocks = (m + kMc - 1) / kMc;
  const std::int64_t col_chunks = (n + kNc - 1) / kNc;
  const std::int64_t padded_n = col_chunks * kNc;
  std::vector<float> packed_b(static_cast<std::size_t>(std::min(k, kKc) * padded_n));
  for (std::int64_t p0 = 0; p0 < k; p0 += kKc) {
    const std::int64_t kc = std::min(kKc, k - p0);
    // Packing is a copy: thread it only when B's panel is large.
    const std::int64_t pack_grain = kc * n >= kParallelPackElements ? 1 : col_chunks;
    pool.ParallelFor(0, col_chunks, pack_grain, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t chunk = begin; chunk < end; ++chunk) {
        const std::int64_t j0 = chunk * kNc;
        PackB<kNr>(b, p0, kc, j0, std::min(kNc, n - j0), packed_b.data() + j0 * kc);
      }
    });
    const std::int64_t unit_flops = std::min(kMc, m) * std::min(kNc, n) * kc;
    const std::int64_t grain = std::max<std::int64_t>(1, kMinTaskMacs / unit_flops);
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
          PackA<kMr>(a, i0, mc, p0, kc, packed_a);
          packed_block = block;
        }
        const std::int64_t j0 = chunk * kNc;
        const std::int64_t nc = std::min(kNc, n - j0);
        for (std::int64_t jr = 0; jr < nc; jr += kNr) {
          const float* b_panel = packed_b.data() + (j0 + jr) * kc;
          for (std::int64_t ir = 0; ir < mc; ir += kMr) {
            Kernel::Run(kc, packed_a + ir * kc, b_panel, acc);
            StoreTile<kNr>(acc, std::min(kMr, mc - ir), std::min(kNr, nc - jr),
                           c + (i0 + ir) * ldc + j0 + jr, ldc, alpha, beta, p0 == 0);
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
  const std::int64_t want = pool.num_threads() == 1 ? 1 : 2 * std::int64_t{pool.num_threads()};
  const std::int64_t chunk_size =
      std::clamp<std::int64_t>((n + want - 1) / want, 256, kMaxChunk) & ~std::int64_t{15};
  const std::int64_t chunks = (n + chunk_size - 1) / chunk_size;
  const std::int64_t grain = std::max<std::int64_t>(1, kMinTaskMacs / (k * chunk_size));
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

}  // namespace internal

void Gemm(MatrixView a, MatrixView b, float* c, std::int64_t ldc, float alpha, float beta,
          ThreadPool& pool) {
  internal::GemmWithKernel(internal::GemmKernel::kAuto, a, b, c, ldc, alpha, beta, pool);
}

}  // namespace rml::linalg

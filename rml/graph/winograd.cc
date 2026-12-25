#include "rml/graph/winograd.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "rml/core/check.h"
#include "rml/core/thread_pool.h"
#include "rml/linalg/gemm.h"

// As RML_GCC_CLONES in kernels.cc: compile the transforms for each x86-64 vector
// level, which Clang cannot do for functions that call inline ones.
#if defined(__x86_64__) && defined(__ELF__) && !defined(__clang__) && \
    !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#define RML_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define RML_CLONES
#endif
#define RML_INLINE inline __attribute__((always_inline))
// The rows a step reads and writes never overlap.
#if defined(__clang__)
#define RML_IVDEP _Pragma("clang loop vectorize(assume_safety)")
#else
#define RML_IVDEP _Pragma("GCC ivdep")
#endif

namespace rml::graph::kernels {

namespace {

constexpr std::int64_t kTile = 4;   // Output tile side.
constexpr std::int64_t kPatch = 6;  // Input tile side.
constexpr std::int64_t kPoints = 36;
constexpr std::int64_t kMaxWidth = 32;  // Widest panel of any micro-kernel.
constexpr std::int64_t kRunTiles = 8;
constexpr std::int64_t kLine = kTile * kRunTiles + 16;

// Horizontally adjacent tiles that fill columns [column, column + count) of a
// panel: row `ty` of an image's tile grid from tile `tx` on. At most kRunTiles.
struct Run {
  std::int64_t image, ty, tx, count, column;
};

struct Geometry {
  std::int64_t h, w, pad, oh, ow;
  std::int64_t in_stride, out_stride;  // Floats from one image to the next.
};

// out = B^T in along one axis of the tile, elementwise over n columns.
template <typename In, typename Out>
RML_INLINE void InputStep(const In& in, Out&& out, std::int64_t begin, std::int64_t end) {
  RML_IVDEP
  for (std::int64_t t = begin; t < end; ++t) {
    const float a = in[0][t], b = in[1][t], c = in[2][t], d = in[3][t], e = in[4][t], f = in[5][t];
    const float ce = e - 4.0f * c, bd = d - 4.0f * b;
    const float ec = e - c, db = 2.0f * (d - b);
    out[0][t] = 4.0f * (a - c) + (e - c);
    out[1][t] = ce + bd;
    out[2][t] = ce - bd;
    out[3][t] = ec + db;
    out[4][t] = ec - db;
    out[5][t] = 4.0f * (b - d) + (f - d);
  }
}

// out = A^T in.
template <typename In, typename Out>
RML_INLINE void OutputStep(const In& in, Out&& out, std::int64_t n) {
  RML_IVDEP
  for (std::int64_t t = 0; t < n; ++t) {
    const float s12 = in[1][t] + in[2][t], d12 = in[1][t] - in[2][t];
    const float s34 = in[3][t] + in[4][t], d34 = in[3][t] - in[4][t];
    out[0][t] = in[0][t] + s12 + s34;
    out[1][t] = d12 + 2.0f * d34;
    out[2][t] = s12 + 4.0f * s34;
    out[3][t] = d12 + 8.0f * d34 + in[5][t];
  }
}

// Deals a run's transformed rows out to tiles: lines[i][4 t + j] goes to
// columns[i][j] at t, W floats apart in j.
RML_INLINE void SplitTiles(const float (*lines)[kLine], std::int64_t count, std::int64_t width,
                           float* columns) {
  for (std::int64_t i = 0; i < kPatch; ++i) {
    for (std::int64_t j = 0; j < kPatch; ++j) {
      float* to = columns + (kPatch * i + j) * width;
      for (std::int64_t t = 0; t < count; ++t) to[t] = lines[i][kTile * t + j];
    }
  }
}

// The inverse for a row of output tiles: out[4 t + j] = tile[j][t] + bias, for
// the first `length` floats.
RML_INLINE void JoinTiles(const float* const* tile, std::int64_t length, float bias, float* out) {
  for (std::int64_t x = 0; x < length; ++x) out[x] = tile[x % kTile][x / kTile] + bias;
}

// Transforms the tiles of one input channel into row `channel` of the 36
// panels, which start `point_stride` floats apart.
template <std::int64_t W>
RML_INLINE void InputChannel(const float* x, const Geometry& g, const std::vector<Run>& runs,
                             std::int64_t channel, float* panels, std::int64_t point_stride) {
  alignas(64) float columns[kPatch][kPatch][W] = {};
  for (const Run& run : runs) {
    // Down the columns first, on whole image rows: `lines` spans the run's
    // tiles, with zeros where they reach into the padding.
    alignas(64) float lines[kPatch][kLine];
    const std::int64_t length = kTile * run.count + kPatch - kTile;
    const std::int64_t x0 = kTile * run.tx - g.pad;
    const std::int64_t y0 = kTile * run.ty - g.pad;
    const std::int64_t begin = std::clamp<std::int64_t>(-x0, 0, length);
    const std::int64_t end = std::clamp<std::int64_t>(g.w - x0, begin, length);
    alignas(64) static constexpr float kZeros[kLine] = {};
    const float* rows[kPatch];
    for (std::int64_t i = 0; i < kPatch; ++i) {
      const bool inside = y0 + i >= 0 && y0 + i < g.h;
      rows[i] = inside ? x + run.image * g.in_stride + (y0 + i) * g.w + x0 : kZeros;
    }
    InputStep(rows, lines, begin, end);
    for (std::int64_t i = 0; i < kPatch; ++i) {
      std::fill(lines[i], lines[i] + begin, 0.0f);
      std::fill(lines[i] + end, lines[i] + length, 0.0f);
    }
    float* first = columns[0][0] + run.column;
    SplitTiles(lines, run.count, W, first);
  }
  for (std::int64_t i = 0; i < kPatch; ++i) {
    float* out[kPatch];
    for (std::int64_t j = 0; j < kPatch; ++j) {
      out[j] = panels + (kPatch * i + j) * point_stride + channel * W;
    }
    InputStep(columns[i], out, 0, W);
  }
}

// Transforms the products of one output channel, [36, W] at `products`, back
// into its tiles of `plane`.
template <std::int64_t W>
RML_INLINE void OutputChannel(const float* products, const Geometry& g,
                              const std::vector<Run>& runs, float bias, float* y) {
  alignas(64) float half[kPatch][kTile][W];
  for (std::int64_t j = 0; j < kPatch; ++j) {
    const float* in[kPatch];
    for (std::int64_t i = 0; i < kPatch; ++i) in[i] = products + (kPatch * i + j) * W;
    OutputStep(in, half[j], W);
  }
  for (std::int64_t i = 0; i < kTile; ++i) {
    const float* in[kPatch];
    for (std::int64_t j = 0; j < kPatch; ++j) in[j] = half[j][i];
    alignas(64) float tile[kTile][W];
    OutputStep(in, tile, W);
    for (const Run& run : runs) {
      const std::int64_t oy = kTile * run.ty + i;
      if (oy >= g.oh) continue;
      const std::int64_t ox = kTile * run.tx;
      const std::int64_t length = std::min(kTile * run.count, g.ow - ox);
      const float* const from[kTile] = {tile[0] + run.column, tile[1] + run.column,
                                        tile[2] + run.column, tile[3] + run.column};
      float* to = y + run.image * g.out_stride + oy * g.ow + ox;
      JoinTiles(from, length, bias, to);
    }
  }
}

#if defined(__x86_64__)
// The same two transforms for 32-column panels in AVX-512 registers. GCC leaves
// the shuffles between image rows and tiles scalar, and going through memory
// in pieces defeats store forwarding, so whole vectors move throughout.
#define RML_AVX512 __attribute__((target("avx512f")))

struct Six {
  __m512 v[kPatch];
};

RML_AVX512 inline Six InputStep512(const Six& in) {
  const __m512 four = _mm512_set1_ps(4.0f);
  const __m512 a = in.v[0], b = in.v[1], c = in.v[2], d = in.v[3], e = in.v[4], f = in.v[5];
  const __m512 ce = _mm512_fnmadd_ps(four, c, e), bd = _mm512_fnmadd_ps(four, b, d);
  const __m512 ec = _mm512_sub_ps(e, c), db = _mm512_sub_ps(d, b);
  const __m512 db2 = _mm512_add_ps(db, db);
  return {{_mm512_fmadd_ps(four, _mm512_sub_ps(a, c), ec), _mm512_add_ps(ce, bd),
           _mm512_sub_ps(ce, bd), _mm512_add_ps(ec, db2), _mm512_sub_ps(ec, db2),
           _mm512_fnmadd_ps(four, db, _mm512_sub_ps(f, d))}};
}

RML_AVX512 inline void OutputStep512(const Six& in, __m512* out) {
  const __m512 s12 = _mm512_add_ps(in.v[1], in.v[2]), d12 = _mm512_sub_ps(in.v[1], in.v[2]);
  const __m512 s34 = _mm512_add_ps(in.v[3], in.v[4]), d34 = _mm512_sub_ps(in.v[3], in.v[4]);
  out[0] = _mm512_add_ps(in.v[0], _mm512_add_ps(s12, s34));
  out[1] = _mm512_fmadd_ps(_mm512_set1_ps(2.0f), d34, d12);
  out[2] = _mm512_fmadd_ps(_mm512_set1_ps(4.0f), s34, s12);
  out[3] = _mm512_add_ps(_mm512_fmadd_ps(_mm512_set1_ps(8.0f), d34, d12), in.v[5]);
}

// Bits [begin, end) of a 16-lane mask, both clamped to it.
inline __mmask16 LaneMask(std::int64_t begin, std::int64_t end) {
  const auto below = [](std::int64_t n) { return (1u << std::clamp<std::int64_t>(n, 0, 16)) - 1u; };
  return static_cast<__mmask16>(below(end) & ~below(begin));
}

RML_AVX512 void InputChannelAvx512(const float* x, const Geometry& g, const std::vector<Run>& runs,
                                   std::int64_t channel, float* panels, std::int64_t point_stride) {
  const __m512i fourth = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0);
  const __m512i next = _mm512_setr_epi32(1, 2, 3, 4, 5, 6, 7, 16, 0, 0, 0, 0, 0, 0, 0, 0);
  const __m512i next1 = _mm512_setr_epi32(1, 2, 3, 4, 5, 6, 7, 17, 0, 0, 0, 0, 0, 0, 0, 0);
  const __m512i one = _mm512_set1_epi32(1);
  for (const Run& run : runs) {
    const std::int64_t x0 = kTile * run.tx - g.pad;
    const std::int64_t y0 = kTile * run.ty - g.pad;
    const std::int64_t vectors = (kTile * run.count + 2 + 15) / 16;
    Six lines[3];  // Row i of the run's 34 columns after the first transform.
    for (std::int64_t v = 0; v < 3; ++v) {
      if (v >= vectors) {
        for (__m512& zero : lines[v].v) zero = _mm512_setzero_ps();
        continue;
      }
      const std::int64_t column = x0 + 16 * v;
      const __mmask16 columns = LaneMask(-column, g.w - column);
      Six rows;
      for (std::int64_t i = 0; i < kPatch; ++i) {
        const bool inside = y0 + i >= 0 && y0 + i < g.h;
        rows.v[i] = inside ? _mm512_maskz_loadu_ps(
                                 columns, x + run.image * g.in_stride + (y0 + i) * g.w + column)
                           : _mm512_setzero_ps();
      }
      lines[v] = InputStep512(rows);
    }
    const __mmask16 tiles = LaneMask(0, run.count);
    for (std::int64_t i = 0; i < kPatch; ++i) {
      const __m512 v0 = lines[0].v[i], v1 = lines[1].v[i], v2 = lines[2].v[i];
      Six tile;
      __m512i index = fourth;
      for (std::int64_t j = 0; j < kTile; ++j) {
        tile.v[j] = _mm512_permutex2var_ps(v0, index, v1);
        index = _mm512_add_epi32(index, one);
      }
      // Columns 4 and 5 of a tile are columns 0 and 1 of the next.
      tile.v[4] = _mm512_permutex2var_ps(tile.v[0], next, v2);
      tile.v[5] = _mm512_permutex2var_ps(tile.v[1], next1, v2);
      const Six out = InputStep512(tile);
      float* to = panels + kPatch * i * point_stride + channel * kMaxWidth + run.column;
      for (std::int64_t j = 0; j < kPatch; ++j) {
        _mm512_mask_storeu_ps(to + j * point_stride, tiles, out.v[j]);
      }
    }
  }
}

RML_AVX512 void OutputChannelAvx512(const float* products, const Geometry& g,
                                    const std::vector<Run>& runs, float bias, float* y) {
  const __m512i pairs = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
  const __m512i low = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
  const __m512i high = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
  const __m512 b = _mm512_set1_ps(bias);
  alignas(64) float half[kTile][kPatch][kMaxWidth];
  const std::int64_t columns = runs.back().column + runs.back().count;
  for (std::int64_t j = 0; j < kPatch; ++j) {
    for (std::int64_t t = 0; t < columns; t += 16) {
      Six in;
      for (std::int64_t i = 0; i < kPatch; ++i) {
        in.v[i] = _mm512_loadu_ps(products + (kPatch * i + j) * kMaxWidth + t);
      }
      __m512 out[kTile];
      OutputStep512(in, out);
      for (std::int64_t i = 0; i < kTile; ++i) _mm512_store_ps(half[i][j] + t, out[i]);
    }
  }
  for (const Run& run : runs) {
    const __mmask16 tiles = LaneMask(0, run.count);
    const std::int64_t ox = kTile * run.tx;
    const std::int64_t length = std::min(kTile * run.count, g.ow - ox);
    for (std::int64_t i = 0; i < std::min(kTile, g.oh - kTile * run.ty); ++i) {
      Six in;
      for (std::int64_t j = 0; j < kPatch; ++j) {
        in.v[j] = _mm512_maskz_loadu_ps(tiles, half[i][j] + run.column);
      }
      __m512 out[kTile];
      OutputStep512(in, out);
      const __m512d ab = _mm512_castps_pd(_mm512_permutex2var_ps(out[0], pairs, out[1]));
      const __m512d cd = _mm512_castps_pd(_mm512_permutex2var_ps(out[2], pairs, out[3]));
      const __m512 lo = _mm512_castpd_ps(_mm512_permutex2var_pd(ab, low, cd));
      const __m512 hi = _mm512_castpd_ps(_mm512_permutex2var_pd(ab, high, cd));
      float* to = y + run.image * g.out_stride + (kTile * run.ty + i) * g.ow + ox;
      _mm512_mask_storeu_ps(to, LaneMask(0, length), _mm512_add_ps(lo, b));
      if (length > 16) {
        _mm512_mask_storeu_ps(to + 16, LaneMask(0, length - 16), _mm512_add_ps(hi, b));
      }
    }
  }
}
#endif

RML_CLONES void InputTransformPortable(const float* x, std::int64_t channels, const Geometry& g,
                                       const std::vector<Run>& runs, std::int64_t width,
                                       float* panels, std::int64_t point_stride) {
  for (std::int64_t c = 0; c < channels; ++c) {
    const float* plane = x + c * g.h * g.w;
    switch (width) {
      case 8:
        InputChannel<8>(plane, g, runs, c, panels, point_stride);
        break;
      case 12:
        InputChannel<12>(plane, g, runs, c, panels, point_stride);
        break;
      case 16:
        InputChannel<16>(plane, g, runs, c, panels, point_stride);
        break;
      default:
        RML_CHECK(false, "winograd: unexpected panel width");
    }
  }
}

RML_CLONES void OutputTransformPortable(const float* products, std::int64_t channels,
                                        const Geometry& g, const std::vector<Run>& runs,
                                        std::int64_t width, const float* bias, float* y) {
  for (std::int64_t o = 0; o < channels; ++o) {
    const float* in = products + o * kPoints * width;
    float* plane = y + o * g.oh * g.ow;
    const float b = bias != nullptr ? bias[o] : 0.0f;
    switch (width) {
      case 8:
        OutputChannel<8>(in, g, runs, b, plane);
        break;
      case 12:
        OutputChannel<12>(in, g, runs, b, plane);
        break;
      case 16:
        OutputChannel<16>(in, g, runs, b, plane);
        break;
      default:
        RML_CHECK(false, "winograd: unexpected panel width");
    }
  }
}

void InputTransform(const float* x, std::int64_t channels, const Geometry& g,
                    const std::vector<Run>& runs, std::int64_t width, float* panels,
                    std::int64_t point_stride) {
#if defined(__x86_64__)
  if (width == kMaxWidth) {  // Only the AVX-512 micro-kernel has panels this wide.
    for (std::int64_t c = 0; c < channels; ++c) {
      InputChannelAvx512(x + c * g.h * g.w, g, runs, c, panels, point_stride);
    }
    return;
  }
#endif
  InputTransformPortable(x, channels, g, runs, width, panels, point_stride);
}

void OutputTransform(const float* products, std::int64_t channels, const Geometry& g,
                     const std::vector<Run>& runs, std::int64_t width, const float* bias,
                     float* y) {
#if defined(__x86_64__)
  if (width == kMaxWidth) {
    for (std::int64_t o = 0; o < channels; ++o) {
      OutputChannelAvx512(products + o * kPoints * width, g, runs, bias != nullptr ? bias[o] : 0.0f,
                          y + o * g.oh * g.ow);
    }
    return;
  }
#endif
  OutputTransformPortable(products, channels, g, runs, width, bias, y);
}

float* Align64(std::vector<float>& v) {
  const auto address = reinterpret_cast<std::uintptr_t>(v.data());
  return v.data() + (64 - address % 64) % 64 / sizeof(float);
}

}  // namespace

WinogradFilters::WinogradFilters(const float* w, std::int64_t out, std::int64_t in,
                                 linalg::internal::GemmKernel kernel)
    : out_(out), in_(in) {
  constexpr double kG[kPatch][3] = {{1.0 / 4, 0, 0},
                                    {-1.0 / 6, -1.0 / 6, -1.0 / 6},
                                    {-1.0 / 6, 1.0 / 6, -1.0 / 6},
                                    {1.0 / 24, 1.0 / 12, 1.0 / 6},
                                    {1.0 / 24, -1.0 / 12, 1.0 / 6},
                                    {0, 0, 1}};
  std::vector<float> point(static_cast<std::size_t>(out * in));
  for (std::int64_t p = 0; p < kPoints; ++p) {
    for (std::int64_t f = 0; f < out * in; ++f) {
      double sum = 0.0;
      for (std::int64_t i = 0; i < 3; ++i) {
        for (std::int64_t j = 0; j < 3; ++j) {
          sum += kG[p / kPatch][i] * kG[p % kPatch][j] * w[f * 9 + 3 * i + j];
        }
      }
      point[static_cast<std::size_t>(f)] = static_cast<float>(sum);
    }
    points_.emplace_back(linalg::RowMajor(point.data(), out, in, in), kernel);
  }
}

bool WinogradFilters::Pays(std::int64_t out, std::int64_t in, std::int64_t n, std::int64_t oh,
                           std::int64_t ow) {
  const std::int64_t tiles = n * ((oh + kTile - 1) / kTile) * ((ow + kTile - 1) / kTile);
  const std::int64_t panels = (tiles + kMaxWidth - 1) / kMaxWidth;
  return out >= 16 && in >= 16 && n * oh * ow * 9 >= 2 * kPoints * kMaxWidth * panels;
}

void WinogradConv2d(const WinogradFilters& filters, const float* x, std::int64_t n, std::int64_t h,
                    std::int64_t w, std::int64_t pad, const float* bias, float* y,
                    ThreadPool& pool) {
  const std::int64_t in = filters.in_channels();
  const std::int64_t out = filters.out_channels();
  const std::int64_t oh = h + 2 * pad - 2;
  const std::int64_t ow = w + 2 * pad - 2;
  const Geometry g{h, w, pad, oh, ow, in * h * w, out * oh * ow};
  if (n * in * out == 0 || g.oh <= 0 || g.ow <= 0) return;
  const std::int64_t width = filters.point(0).panel_cols();
  const std::int64_t tiles_x = (g.ow + kTile - 1) / kTile;
  const std::int64_t tiles = tiles_x * ((g.oh + kTile - 1) / kTile);
  // A step is a panel of tiles, across images if they are small, and less than
  // a panel when that would leave threads idle.
  const std::int64_t threads = pool.available_threads();
  const std::int64_t step =
      std::clamp<std::int64_t>((n * tiles + threads - 1) / threads, width / 2, width);
  const std::int64_t steps = (n * tiles + step - 1) / step;
  // One line past a power of two, so that the 36 panels a transform writes to
  // do not fall into one L1 set.
  const std::int64_t point_stride = in * width + 16;

  constexpr std::int64_t kTaskMacs = 1 << 18;
  const std::int64_t grain = std::max<std::int64_t>(1, kTaskMacs / (kPoints * in * out * step));
  pool.ParallelFor(0, steps, grain, [&](std::int64_t begin, std::int64_t end) {
    // Kept per thread: at a few hundred KB, a small batch would spend longer
    // faulting in and clearing fresh pages than computing.
    thread_local std::vector<float> scratch;
    const std::int64_t panel_floats = (kPoints * point_stride + 15) / 16 * 16;
    const auto floats = static_cast<std::size_t>(panel_floats + out * kPoints * width + 16);
    if (scratch.size() < floats) scratch.resize(floats);
    float* panels = Align64(scratch);
    float* products = panels + panel_floats;
    std::vector<Run> runs;
    for (std::int64_t unit = begin; unit < end; ++unit) {
      const std::int64_t first = unit * step;
      const std::int64_t count = std::min(step, n * tiles - first);
      runs.clear();
      for (std::int64_t t = 0; t < count;) {
        const std::int64_t tile = (first + t) % tiles;
        const std::int64_t tx = tile % tiles_x;
        const std::int64_t length = std::min({count - t, tiles_x - tx, kRunTiles});
        runs.push_back({(first + t) / tiles, tile / tiles_x, tx, length, t});
        t += length;
      }
      InputTransform(x, in, g, runs, width, panels, point_stride);
      for (std::int64_t p = 0; p < kPoints; ++p) {
        for (std::int64_t c0 = 0; c0 < in; c0 += linalg::PackedA::kDepth) {
          linalg::GemmPanel(filters.point(p), c0, panels + p * point_stride + c0 * width, count,
                            products + p * width, kPoints * width, nullptr);
        }
      }
      OutputTransform(products, out, g, runs, width, bias, y);
    }
  });
}

}  // namespace rml::graph::kernels

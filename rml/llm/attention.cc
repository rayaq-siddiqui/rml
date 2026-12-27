#include "rml/llm/attention.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <utility>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/fast_exp.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/kernels.h"
#include "rml/llm/kv_cache.h"

namespace rml::llm {
namespace {

std::int64_t WindowStart(const AttentionShape& shape, std::int64_t pos) {
  return shape.sliding_window ? std::max<std::int64_t>(0, pos - *shape.sliding_window + 1) : 0;
}

#if defined(__x86_64__)

bool HasAvx2() {
  static const bool has = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return has;
}

// Four sums of eight lanes: `vfmadd` takes 4 cycles and starts two a cycle.
__attribute__((target("avx2,fma"))) float DotAvx2(const float* a, const float* b, std::int64_t n) {
  __m256 sums[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                    _mm256_setzero_ps()};
  std::int64_t d = 0;
  for (; d + 32 <= n; d += 32) {
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
      sums[j] =
          _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8 * j), _mm256_loadu_ps(b + d + 8 * j), sums[j]);
    }
  }
  const __m256 all =
      _mm256_add_ps(_mm256_add_ps(sums[0], sums[1]), _mm256_add_ps(sums[2], sums[3]));
  const __m128 half = _mm_add_ps(_mm256_castps256_ps128(all), _mm256_extractf128_ps(all, 1));
  const __m128 pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
  float sum = _mm_cvtss_f32(_mm_add_ss(pair, _mm_movehdup_ps(pair)));
  for (; d < n; ++d) sum += a[d] * b[d];
  return sum;
}

__attribute__((target("avx2,fma"))) void AxpyAvx2(float p, const float* x, float* y,
                                                  std::int64_t n) {
  const __m256 scale = _mm256_set1_ps(p);
  std::int64_t d = 0;
  for (; d + 8 <= n; d += 8) {
    _mm256_storeu_ps(y + d, _mm256_fmadd_ps(scale, _mm256_loadu_ps(x + d), _mm256_loadu_ps(y + d)));
  }
  for (; d < n; ++d) y[d] += p * x[d];
}

#endif

// y += p * x.
void Axpy(float p, const float* x, float* y, std::int64_t n) {
#if defined(__x86_64__)
  if (HasAvx2()) {
    AxpyAvx2(p, x, y, n);
    return;
  }
#endif
  for (std::int64_t d = 0; d < n; ++d) y[d] += p * x[d];
}

// Four independent partial sums, so the loop is not one long dependency chain
// and the compiler can keep them in vector lanes.
float Dot(const float* a, const float* b, std::int64_t n) {
#if defined(__x86_64__)
  if (HasAvx2()) return DotAvx2(a, b, n);
#endif
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  std::int64_t d = 0;
  for (; d + 4 <= n; d += 4) {
    s0 += a[d] * b[d];
    s1 += a[d + 1] * b[d + 1];
    s2 += a[d + 2] * b[d + 2];
    s3 += a[d + 3] * b[d + 3];
  }
  for (; d < n; ++d) s0 += a[d] * b[d];
  return (s0 + s1) + (s2 + s3);
}

// One head's `n` keys (which = 0) or values (1) at `position`, from channel
// `offset` on, as f32: the cache's own entries, or their widening into
// `buffer`.
template <class T>
const float* HeadRow(const KvCache& cache, std::int64_t layer, std::int64_t position, int which,
                     std::int64_t offset, std::int64_t n, float* buffer) {
  if constexpr (std::is_same_v<T, float>) {
    return (which == 0 ? cache.Key(layer, position) : cache.Value(layer, position)) + offset;
  } else if constexpr (std::is_same_v<T, Float16>) {
    const Float16* row =
        which == 0 ? cache.KeyF16(layer, position) : cache.ValueF16(layer, position);
    HalfToFloat(row + offset, buffer, static_cast<std::size_t>(n));
    return buffer;
  } else {
    const KvCache::QuantizedRow row =
        which == 0 ? cache.KeyI8(layer, position) : cache.ValueI8(layer, position);
    const std::int64_t group = cache.quant_group();
    for (std::int64_t g = 0; g < n / group; ++g) {
      const float scale = row.scales[offset / group + g];
      const std::int8_t* values = row.values + offset + g * group;
      for (std::int64_t i = 0; i < group; ++i) {
        buffer[g * group + i] = static_cast<float>(values[i]) * scale;
      }
    }
    return buffer;
  }
}

// Keys, and values, taken together: widened once for all the queries that
// read them. All scores of a block come before any of its values is used, so
// that L1 holds the block's keys (16 KiB at 128 channels) and then its values,
// each with the scores (16 KiB for 32 queries of 4 heads).
constexpr std::int64_t kKeyBlock = 32;
constexpr std::int64_t kQueryBlock = 32;

#if defined(__x86_64__)

#define RML_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")))

bool HasAvx512() {
  static const bool has = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                          __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
  return has;
}

RML_AVX512 inline __mmask16 Lanes(std::int64_t left) {
  return left >= 16 ? __mmask16{0xFFFF} : static_cast<__mmask16>((1U << left) - 1);
}

// The sums of the four vectors.
RML_AVX512 inline __m128 SumEach(__m512 a, __m512 b, __m512 c, __m512 d) {
  const __m512 ab = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
  const __m512 cd = _mm512_add_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
  const __m512 all =
      _mm512_add_ps(_mm512_shuffle_ps(ab, cd, 0x44), _mm512_shuffle_ps(ab, cd, 0xEE));
  const __m256 half = _mm256_add_ps(_mm512_castps512_ps256(all), _mm512_extractf32x8_ps(all, 1));
  return _mm_add_ps(_mm256_castps256_ps128(half), _mm256_extractf128_ps(half, 1));
}

// out[i][t] = q[i] · k[t] for Q queries and four keys at a time, padding the
// last four by repeating a key. Every product is summed in the same order for
// any Q and n. With Q = 3 the 12 sums, 3 queries and 4 keys (as operands) keep
// both FMA units busy through their latency of 4.
template <int Q>
RML_AVX512 void ScoresAvx512(const float* const* q, const float* k, std::int64_t n,
                             std::int64_t dim, float* const* out) {
  for (std::int64_t t = 0; t < n; t += 4) {
    const float* rows[4];
    for (std::int64_t j = 0; j < 4; ++j) rows[j] = k + std::min(t + j, n - 1) * dim;
    __m512 sum[Q][4];
#pragma GCC unroll 4
    for (int i = 0; i < Q; ++i) {
#pragma GCC unroll 4
      for (int j = 0; j < 4; ++j) sum[i][j] = _mm512_setzero_ps();
    }
    for (std::int64_t d = 0; d < dim; d += 16) {
      const __mmask16 lanes = Lanes(dim - d);
      __m512 x[Q];
#pragma GCC unroll 4
      for (int i = 0; i < Q; ++i) x[i] = _mm512_maskz_loadu_ps(lanes, q[i] + d);
#pragma GCC unroll 4
      for (int j = 0; j < 4; ++j) {
        const __m512 y = _mm512_maskz_loadu_ps(lanes, rows[j] + d);
#pragma GCC unroll 4
        for (int i = 0; i < Q; ++i) sum[i][j] = _mm512_fmadd_ps(x[i], y, sum[i][j]);
      }
    }
    const auto used = static_cast<__mmask8>(Lanes(std::min<std::int64_t>(4, n - t)));
#pragma GCC unroll 4
    for (int i = 0; i < Q; ++i) {
      _mm_mask_storeu_ps(out[i] + t, used, SumEach(sum[i][0], sum[i][1], sum[i][2], sum[i][3]));
    }
  }
}

// Multiplies x[0, n) by `scale` and returns the largest product.
RML_AVX512 float ScaleAndMaxAvx512(float* x, std::int64_t n, float scale) {
  __m512 max = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  for (std::int64_t i = 0; i < n; i += 16) {
    const __mmask16 lanes = Lanes(n - i);
    const __m512 y = _mm512_mul_ps(_mm512_maskz_loadu_ps(lanes, x + i), _mm512_set1_ps(scale));
    _mm512_mask_storeu_ps(x + i, lanes, y);
    max = _mm512_mask_max_ps(max, lanes, max, y);
  }
  return _mm512_reduce_max_ps(max);
}

// Replaces x[0, n) by exp(x - max) and returns the sum.
RML_AVX512 float ExpAndSumAvx512(float* x, std::int64_t n, float max) {
  for (std::int64_t i = 0; i < n; i += 16) {
    const __mmask16 lanes = Lanes(n - i);
    _mm512_mask_storeu_ps(x + i, lanes,
                          _mm512_sub_ps(_mm512_maskz_loadu_ps(lanes, x + i), _mm512_set1_ps(max)));
  }
  ExpInPlace({x, static_cast<std::size_t>(n)});
  __m512 sum = _mm512_setzero_ps();
  for (std::int64_t i = 0; i < n; i += 16) {
    sum = _mm512_add_ps(sum, _mm512_maskz_loadu_ps(Lanes(n - i), x + i));
  }
  return _mm512_reduce_add_ps(sum);
}

RML_AVX512 void ScaleAvx512(float* x, std::int64_t n, float scale) {
  for (std::int64_t i = 0; i < n; i += 16) {
    const __mmask16 lanes = Lanes(n - i);
    _mm512_mask_storeu_ps(
        x + i, lanes, _mm512_mul_ps(_mm512_maskz_loadu_ps(lanes, x + i), _mm512_set1_ps(scale)));
  }
}

// y += the sum of p[t] v[t], up to 128 channels of y in registers at a time.
RML_AVX512 void CombineAvx512(const float* p, const float* v, std::int64_t n, std::int64_t dim,
                              float* y) {
  constexpr std::int64_t kVectors = 8;
  for (std::int64_t d = 0; d < dim; d += 16 * kVectors) {
    const std::int64_t vectors = std::min(kVectors, (dim - d + 15) / 16);
    __m512 sum[kVectors];
    __mmask16 lanes[kVectors];
#pragma GCC unroll 8
    for (std::int64_t j = 0; j < kVectors; ++j) {
      lanes[j] = j < vectors ? Lanes(dim - d - 16 * j) : __mmask16{0};
      sum[j] = _mm512_maskz_loadu_ps(lanes[j], y + d + 16 * j);
    }
    for (std::int64_t t = 0; t < n; ++t) {
      const __m512 scale = _mm512_set1_ps(p[t]);
      const float* row = v + t * dim + d;
#pragma GCC unroll 8
      for (std::int64_t j = 0; j < kVectors; ++j) {
        sum[j] = _mm512_fmadd_ps(scale, _mm512_maskz_loadu_ps(lanes[j], row + 16 * j), sum[j]);
      }
    }
#pragma GCC unroll 8
    for (std::int64_t j = 0; j < kVectors; ++j) {
      _mm512_mask_storeu_ps(y + d + 16 * j, lanes[j], sum[j]);
    }
  }
}

#endif

// out[i][t] = q[i] · k[t] for `count` <= 3 queries and `n` rows of `dim` channels.
void Scores(const float* const* q, std::int64_t count, const float* k, std::int64_t n,
            std::int64_t dim, float* const* out) {
#if defined(__x86_64__)
  if (HasAvx512()) {
    const auto fn = count == 3   ? &ScoresAvx512<3>
                    : count == 2 ? &ScoresAvx512<2>
                                 : &ScoresAvx512<1>;
    fn(q, k, n, dim, out);
    return;
  }
#endif
  for (std::int64_t i = 0; i < count; ++i) {
    for (std::int64_t t = 0; t < n; ++t) out[i][t] = Dot(q[i], k + t * dim, dim);
  }
}

// y += the sum of p[t] v[t].
void Combine(const float* p, const float* v, std::int64_t n, std::int64_t dim, float* y) {
#if defined(__x86_64__)
  if (HasAvx512()) {
    CombineAvx512(p, v, n, dim, y);
    return;
  }
#endif
  for (std::int64_t t = 0; t < n; ++t) Axpy(p[t], v + t * dim, y, dim);
}

float ScaleAndMax(float* x, std::int64_t n, float scale) {
#if defined(__x86_64__)
  if (HasAvx512()) return ScaleAndMaxAvx512(x, n, scale);
#endif
  for (std::int64_t i = 0; i < n; ++i) x[i] *= scale;
  return *std::max_element(x, x + n);
}

float ExpAndSum(float* x, std::int64_t n, float max) {
#if defined(__x86_64__)
  if (HasAvx512()) return ExpAndSumAvx512(x, n, max);
#endif
  for (std::int64_t i = 0; i < n; ++i) x[i] -= max;
  ExpInPlace({x, static_cast<std::size_t>(n)});
  float sum = 0.0f;
  for (std::int64_t i = 0; i < n; ++i) sum += x[i];
  return sum;
}

void Scale(float* x, std::int64_t n, float scale) {
#if defined(__x86_64__)
  if (HasAvx512()) {
    ScaleAvx512(x, n, scale);
    return;
  }
#endif
  for (std::int64_t i = 0; i < n; ++i) x[i] *= scale;
}

// One kv head against its query heads of `n` consecutive queries from
// position `pos` on, as one pass of online softmax over blocks of keys. Each
// block is widened once for all queries. A block's maximum is folded in before
// its exponentials are taken, so each output row is rescaled once per block
// rather than once per key.
//
// Blocks start at multiples of kKeyBlock and each query is worked on alone, so
// its output does not depend on the queries it came with.
template <class T>
void AttendQueries(const AttentionShape& shape, const KvCache& cache, std::int64_t layer,
                   const float* q, std::int64_t kv_head, std::int64_t pos, std::int64_t n,
                   float* out) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const std::int64_t head_dim = shape.head_dim;
  const std::int64_t group = shape.num_heads / shape.num_kv_heads;
  const std::int64_t q_size = shape.num_heads * head_dim;
  const std::int64_t rows = n * group;
  const std::int64_t kv_offset = kv_head * head_dim;
  const auto row_offset = [&](std::int64_t r) {
    return (r / group) * q_size + (r % group) * head_dim;
  };
  alignas(64) float block[kKeyBlock * kMaxAttentionHeadDim];
  alignas(64) float p[kQueryBlock * kMaxAttentionGroup * kKeyBlock];
  float max[kQueryBlock * kMaxAttentionGroup];
  float sum[kQueryBlock * kMaxAttentionGroup];
  std::fill_n(max, rows, -kInf);
  std::fill_n(sum, rows, 0.0f);
  for (std::int64_t r = 0; r < rows; ++r) std::fill_n(out + row_offset(r), head_dim, 0.0f);

  const auto widen = [&](std::int64_t begin, std::int64_t len, int which, float* buffer) {
    for (std::int64_t t = 0; t < len; ++t) {
      float* to = buffer + t * head_dim;
      const float* row = HeadRow<T>(cache, layer, begin + t, which, kv_offset, head_dim, to);
      if (row != to) std::copy_n(row, head_dim, to);
    }
  };
  const std::int64_t last = pos + n - 1;
  for (std::int64_t begin = WindowStart(shape, pos) / kKeyBlock * kKeyBlock; begin <= last;
       begin += kKeyBlock) {
    const std::int64_t len = std::min(kKeyBlock, last + 1 - begin);
    // The keys of the block that query row r reads.
    const auto window = [&](std::int64_t r) {
      const std::int64_t query = pos + r / group;
      const std::int64_t first =
          std::clamp<std::int64_t>(WindowStart(shape, query) - begin, 0, len);
      return std::pair{first, std::clamp<std::int64_t>(query + 1 - begin, first, len)};
    };
    widen(begin, len, 0, block);
    for (std::int64_t r = 0; r < rows;) {
      // Up to three rows with the same window.
      constexpr std::int64_t kTogether = 3;
      const float* queries[kTogether];
      float* scores[kTogether];
      const auto [first, end] = window(r);
      std::int64_t count = 0;
      for (; count < kTogether && r < rows && window(r) == std::pair{first, end}; ++count, ++r) {
        queries[count] = q + row_offset(r);
        scores[count] = p + r * kKeyBlock;
      }
      if (first < end) {
        Scores(queries, count, block + first * head_dim, end - first, head_dim, scores);
      }
    }
    widen(begin, len, 1, block);
    for (std::int64_t r = 0; r < rows; ++r) {
      const auto [first, end] = window(r);
      const std::int64_t count = end - first;
      if (count == 0) continue;
      float* w = p + r * kKeyBlock;
      const float block_max = ScaleAndMax(w, count, shape.scale);
      float* acc = out + row_offset(r);
      if (block_max > max[r]) {
        const float correction = std::exp(max[r] - block_max);
        max[r] = block_max;
        sum[r] *= correction;
        Scale(acc, head_dim, correction);
      }
      sum[r] += ExpAndSum(w, count, max[r]);
      Combine(w, block + first * head_dim, count, head_dim, acc);
    }
  }
  for (std::int64_t r = 0; r < rows; ++r) {
    Scale(out + row_offset(r), head_dim, 1.0f / sum[r]);
  }
}

void CheckShape(const AttentionShape& shape, const KvCache& cache, std::int64_t n,
                std::int64_t start) {
  RML_CHECK(shape.num_kv_heads > 0 && shape.num_heads % shape.num_kv_heads == 0,
            "query heads must split evenly over kv heads");
  RML_CHECK(shape.num_kv_heads * shape.head_dim == cache.kv_size(), "cache kv_size mismatch");
  RML_CHECK(start >= 0 && n >= 0 && start + n <= cache.size(), "positions not in the cache");
}

}  // namespace

void Attend(const AttentionShape& shape, const KvCache& cache, std::int64_t layer, const float* q,
            std::int64_t n, std::int64_t start, float* out, ThreadPool* pool) {
  CheckShape(shape, cache, n, start);
  const std::int64_t group = shape.num_heads / shape.num_kv_heads;
  RML_CHECK(group <= kMaxAttentionGroup, "query group too large");
  RML_CHECK(shape.head_dim <= kMaxAttentionHeadDim, "head_dim too large");
  const std::int64_t q_size = shape.num_heads * shape.head_dim;
  const std::int64_t group_size = group * shape.head_dim;
  const auto block_fn = cache.dtype() == DType::kF16  ? &AttendQueries<Float16>
                        : cache.dtype() == DType::kI8 ? &AttendQueries<std::int8_t>
                                                      : &AttendQueries<float>;
  const std::int64_t blocks = (n + kQueryBlock - 1) / kQueryBlock;
  const auto run = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t task = begin; task < end; ++task) {
      const std::int64_t i = task / shape.num_kv_heads * kQueryBlock;
      const std::int64_t h = task % shape.num_kv_heads;
      block_fn(shape, cache, layer, q + i * q_size + h * group_size, h, start + i,
               std::min(kQueryBlock, n - i), out + i * q_size + h * group_size);
    }
  };
  if (pool != nullptr) {
    pool->ParallelFor(0, blocks * shape.num_kv_heads, 1, run);
  } else {
    run(0, blocks * shape.num_kv_heads);
  }
}

void AttendRef(const AttentionShape& shape, const KvCache& cache, std::int64_t layer,
               const float* q, std::int64_t n, std::int64_t start, float* out) {
  CheckShape(shape, cache, n, start);
  const std::int64_t head_dim = shape.head_dim;
  const std::int64_t group = shape.num_heads / shape.num_kv_heads;
  const std::int64_t q_size = shape.num_heads * head_dim;
  std::vector<float> scores(static_cast<std::size_t>(start + n));
  std::vector<float> row(static_cast<std::size_t>(cache.kv_size()));
  // Position j's keys (which = 0) or values (1), every kv head, as f32.
  auto read = [&](std::int64_t j, int which) -> const float* {
    if (cache.dtype() == DType::kF32)
      return which == 0 ? cache.Key(layer, j) : cache.Value(layer, j);
    if (cache.dtype() == DType::kI8) {
      const KvCache::QuantizedRow q8 = which == 0 ? cache.KeyI8(layer, j) : cache.ValueI8(layer, j);
      for (std::size_t d = 0; d < row.size(); ++d) {
        row[d] = q8.values[d] * q8.scales[static_cast<std::int64_t>(d) / cache.quant_group()];
      }
      return row.data();
    }
    const Float16* h = which == 0 ? cache.KeyF16(layer, j) : cache.ValueF16(layer, j);
    for (std::size_t d = 0; d < row.size(); ++d) row[d] = h[d].ToFloat();
    return row.data();
  };
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t pos = start + i;
    const std::int64_t lo = WindowStart(shape, pos);
    for (std::int64_t h = 0; h < shape.num_heads; ++h) {
      const std::int64_t kv_offset = (h / group) * head_dim;
      const float* qh = q + i * q_size + h * head_dim;
      for (std::int64_t j = lo; j <= pos; ++j) {
        const float* k = read(j, 0) + kv_offset;
        float dot = 0.0f;
        for (std::int64_t d = 0; d < head_dim; ++d) dot += qh[d] * k[d];
        scores[static_cast<std::size_t>(j - lo)] = dot * shape.scale;
      }
      Softmax(scores.data(), pos - lo + 1);
      float* o = out + i * q_size + h * head_dim;
      std::fill_n(o, head_dim, 0.0f);
      for (std::int64_t j = lo; j <= pos; ++j) {
        const float* v = read(j, 1) + kv_offset;
        const float p = scores[static_cast<std::size_t>(j - lo)];
        for (std::int64_t d = 0; d < head_dim; ++d) o[d] += p * v[d];
      }
    }
  }
}

}  // namespace rml::llm

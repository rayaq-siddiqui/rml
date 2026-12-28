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

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/fast_exp.h"
#include "rml/core/thread_pool.h"
#include "rml/linalg/gemm.h"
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

// Fetches what HeadRow will read a few keys on. A head's rows lie a whole
// kv_size apart, too far for the hardware to guess, and the cache of a few
// hundred tokens no longer fits in L2: without this, attention takes twice as
// long as its arithmetic.
template <class T>
void PrefetchHeadRow(const KvCache& cache, std::int64_t layer, std::int64_t position, int which,
                     std::int64_t offset, std::int64_t n) {
  constexpr std::int64_t kAhead = 8;
  if (position + kAhead >= cache.size()) return;
  const T* row = nullptr;
  if constexpr (std::is_same_v<T, float>) {
    row = which == 0 ? cache.Key(layer, position + kAhead) : cache.Value(layer, position + kAhead);
  } else if constexpr (std::is_same_v<T, Float16>) {
    row = which == 0 ? cache.KeyF16(layer, position + kAhead)
                     : cache.ValueF16(layer, position + kAhead);
  } else {
    row = (which == 0 ? cache.KeyI8(layer, position + kAhead)
                      : cache.ValueI8(layer, position + kAhead))
              .values;
  }
  const char* bytes = reinterpret_cast<const char*>(row + offset);
  for (std::size_t line = 0; line < static_cast<std::size_t>(n) * sizeof(T); line += 64) {
    __builtin_prefetch(bytes + line);
  }
}

// One kv head against one query's group of heads, keys taken kTile at a time.
//
// The tile's scores sit in a [group, kTile] stack array; the running output
// is [group, head_dim] (at most 32 KiB, L1-resident). Each key and value row
// is loaded once and used by every head in the group, which is where GQA
// saves its memory traffic. A tile's maximum is folded in before its
// exponentials are taken, so each output row is rescaled once per tile rather
// than once per key. An f16 or int8 cache row is widened into a head_dim
// stack buffer as it is read.
template <class T>
void AttendGroup(const AttentionShape& shape, const KvCache& cache, std::int64_t layer,
                 const float* q, std::int64_t kv_head, std::int64_t pos, float* out) {
  constexpr std::int64_t kTile = 32;
  const std::int64_t head_dim = shape.head_dim;
  const std::int64_t group = shape.num_heads / shape.num_kv_heads;
  const std::int64_t kv_offset = kv_head * head_dim;
  float max[kMaxAttentionGroup];
  float sum[kMaxAttentionGroup];
  float scores[kMaxAttentionGroup][kTile];
  float acc[kMaxAttentionGroup * kMaxAttentionHeadDim];
  float row[kMaxAttentionHeadDim];
  std::fill_n(max, group, -std::numeric_limits<float>::infinity());
  std::fill_n(sum, group, 0.0f);
  std::fill_n(acc, group * head_dim, 0.0f);

  for (std::int64_t begin = WindowStart(shape, pos); begin <= pos; begin += kTile) {
    const std::int64_t len = std::min(kTile, pos + 1 - begin);
    for (std::int64_t t = 0; t < len; ++t) {
      PrefetchHeadRow<T>(cache, layer, begin + t, 0, kv_offset, head_dim);
      const float* k = HeadRow<T>(cache, layer, begin + t, 0, kv_offset, head_dim, row);
      for (std::int64_t g = 0; g < group; ++g) {
        scores[g][t] = Dot(q + g * head_dim, k, head_dim) * shape.scale;
      }
    }
    for (std::int64_t g = 0; g < group; ++g) {
      const float tile_max = *std::max_element(scores[g], scores[g] + len);
      const float new_max = std::max(max[g], tile_max);
      const float correction = std::exp(max[g] - new_max);
      max[g] = new_max;
      for (std::int64_t t = 0; t < len; ++t) scores[g][t] -= new_max;
      ExpInPlace({scores[g], static_cast<std::size_t>(len)});
      float tile_sum = 0.0f;
      for (std::int64_t t = 0; t < len; ++t) tile_sum += scores[g][t];
      sum[g] = sum[g] * correction + tile_sum;
      if (correction != 1.0f) {
        float* a = acc + g * head_dim;
        for (std::int64_t d = 0; d < head_dim; ++d) a[d] *= correction;
      }
    }
    for (std::int64_t t = 0; t < len; ++t) {
      PrefetchHeadRow<T>(cache, layer, begin + t, 1, kv_offset, head_dim);
      const float* v = HeadRow<T>(cache, layer, begin + t, 1, kv_offset, head_dim, row);
      for (std::int64_t g = 0; g < group; ++g) {
        Axpy(scores[g][t], v, acc + g * head_dim, head_dim);
      }
    }
  }
  for (std::int64_t g = 0; g < group; ++g) {
    const float inv = 1.0f / sum[g];
    for (std::int64_t d = 0; d < head_dim; ++d) out[g * head_dim + d] = acc[g * head_dim + d] * inv;
  }
}

// Queries taken together when a prompt brings several, and the keys they share.
constexpr std::int64_t kQueryBlock = 32;
constexpr std::int64_t kKeyBlock = 64;
constexpr std::int64_t kMinBlockQueries = 4;

// Working memory of AttendQueries, kept per thread so that only a thread's
// first prompt allocates it.
struct QueryBlockScratch {
  std::vector<float> queries;  // [rows, head_dim]
  std::vector<float> acc;      // [rows, head_dim]
  std::vector<float> kv;       // [kKeyBlock, head_dim]
  std::vector<float> scores;   // [rows, kKeyBlock]
};

// One kv head against its query heads of `n` consecutive queries from
// position `pos` on. The same online softmax as AttendGroup, but the block of
// keys is widened once for all queries, and scores and outputs are matrix
// products: Q K^T, then P V. Positions a query must not see get
// weight 0.
template <class T>
void AttendQueries(const AttentionShape& shape, const KvCache& cache, std::int64_t layer,
                   const float* q, std::int64_t kv_head, std::int64_t pos, std::int64_t n,
                   float* out, ThreadPool& serial) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const std::int64_t head_dim = shape.head_dim;
  const std::int64_t group = shape.num_heads / shape.num_kv_heads;
  const std::int64_t q_size = shape.num_heads * head_dim;
  const std::int64_t rows = n * group;
  const std::int64_t kv_offset = kv_head * head_dim;
  thread_local QueryBlockScratch scratch;
  const auto size = [](std::int64_t count) { return static_cast<std::size_t>(count); };
  scratch.queries.resize(size(rows * head_dim));
  scratch.acc.assign(size(rows * head_dim), 0.0f);
  scratch.kv.resize(size(kKeyBlock * head_dim));
  scratch.scores.resize(size(rows * kKeyBlock));
  float* queries = scratch.queries.data();
  float* acc = scratch.acc.data();
  float* kv = scratch.kv.data();
  float* scores = scratch.scores.data();
  for (std::int64_t i = 0; i < n; ++i) {
    std::copy_n(q + i * q_size, group * head_dim, queries + i * group * head_dim);
  }
  float max[kQueryBlock * kMaxAttentionGroup];
  float sum[kQueryBlock * kMaxAttentionGroup];
  std::fill_n(max, rows, -kInf);
  std::fill_n(sum, rows, 0.0f);

  const auto widen = [&](std::int64_t begin, std::int64_t len, int which) {
    for (std::int64_t t = 0; t < len; ++t) {
      float* to = kv + t * head_dim;
      const float* row = HeadRow<T>(cache, layer, begin + t, which, kv_offset, head_dim, to);
      if (row != to) std::copy_n(row, head_dim, to);
    }
  };
  const std::int64_t last = pos + n - 1;
  for (std::int64_t begin = WindowStart(shape, pos); begin <= last; begin += kKeyBlock) {
    const std::int64_t len = std::min(kKeyBlock, last + 1 - begin);
    const linalg::MatrixView block = linalg::RowMajor(kv, len, head_dim, head_dim);
    widen(begin, len, 0);
    linalg::Gemm(linalg::RowMajor(queries, rows, head_dim, head_dim), block.Transposed(), scores,
                 kKeyBlock, shape.scale, 0.0f, serial);
    for (std::int64_t r = 0; r < rows; ++r) {
      float* p = scores + r * kKeyBlock;
      const std::int64_t query = pos + r / group;
      const std::int64_t first =
          std::clamp<std::int64_t>(WindowStart(shape, query) - begin, 0, len);
      const std::int64_t end = std::clamp<std::int64_t>(query + 1 - begin, first, len);
      std::fill(p, p + first, 0.0f);
      std::fill(p + end, p + len, 0.0f);
      if (first == end) continue;
      const float new_max = std::max(max[r], *std::max_element(p + first, p + end));
      const float correction = std::exp(max[r] - new_max);
      max[r] = new_max;
      for (std::int64_t t = first; t < end; ++t) p[t] -= new_max;
      ExpInPlace({p + first, size(end - first)});
      float tile_sum = 0.0f;
      for (std::int64_t t = first; t < end; ++t) tile_sum += p[t];
      sum[r] = sum[r] * correction + tile_sum;
      if (correction != 1.0f) {
        float* a = acc + r * head_dim;
        for (std::int64_t d = 0; d < head_dim; ++d) a[d] *= correction;
      }
    }
    widen(begin, len, 1);
    linalg::Gemm(linalg::RowMajor(scores, rows, len, kKeyBlock), block, acc, head_dim, 1.0f, 1.0f,
                 serial);
  }
  for (std::int64_t r = 0; r < rows; ++r) {
    const float inv = 1.0f / sum[r];
    float* o = out + (r / group) * q_size + (r % group) * head_dim;
    for (std::int64_t d = 0; d < head_dim; ++d) o[d] = acc[r * head_dim + d] * inv;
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
            std::int64_t n, std::int64_t start, float* out, ThreadPool* pool, Products products) {
  CheckShape(shape, cache, n, start);
  const std::int64_t group = shape.num_heads / shape.num_kv_heads;
  RML_CHECK(group <= kMaxAttentionGroup, "query group too large");
  RML_CHECK(shape.head_dim <= kMaxAttentionHeadDim, "head_dim too large");
  const std::int64_t q_size = shape.num_heads * shape.head_dim;
  const std::int64_t group_size = group * shape.head_dim;
  const auto group_fn = cache.dtype() == DType::kF16  ? &AttendGroup<Float16>
                        : cache.dtype() == DType::kI8 ? &AttendGroup<std::int8_t>
                                                      : &AttendGroup<float>;
  if (n >= kMinBlockQueries && products == Products::kFastest) {
    const auto block_fn = cache.dtype() == DType::kF16  ? &AttendQueries<Float16>
                          : cache.dtype() == DType::kI8 ? &AttendQueries<std::int8_t>
                                                        : &AttendQueries<float>;
    static ThreadPool* serial = new ThreadPool(1);
    const std::int64_t blocks = (n + kQueryBlock - 1) / kQueryBlock;
    const auto run = [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t task = begin; task < end; ++task) {
        const std::int64_t i = task / shape.num_kv_heads * kQueryBlock;
        const std::int64_t h = task % shape.num_kv_heads;
        block_fn(shape, cache, layer, q + i * q_size + h * group_size, h, start + i,
                 std::min(kQueryBlock, n - i), out + i * q_size + h * group_size, *serial);
      }
    };
    if (pool != nullptr) {
      pool->ParallelFor(0, blocks * shape.num_kv_heads, 1, run);
    } else {
      run(0, blocks * shape.num_kv_heads);
    }
    return;
  }
  auto tasks = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t task = begin; task < end; ++task) {
      const std::int64_t i = task / shape.num_kv_heads;
      const std::int64_t h = task % shape.num_kv_heads;
      group_fn(shape, cache, layer, q + i * q_size + h * group_size, h, start + i,
               out + i * q_size + h * group_size);
    }
  };
  const std::int64_t num_tasks = n * shape.num_kv_heads;
  if (pool != nullptr) {
    pool->ParallelFor(0, num_tasks, 1, tasks);
  } else {
    tasks(0, num_tasks);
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

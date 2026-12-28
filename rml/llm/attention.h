#ifndef RML_LLM_ATTENTION_H_
#define RML_LLM_ATTENTION_H_

// Causal grouped-query attention over the KV cache.
// https://rayaq.ca/ml-models/attention
//
// Query i, at position start + i, attends to every cached position j with
// lo <= j <= start + i (lo = 0, or the start of the sliding window), through
// the key/value head its query head shares with the rest of its group:
//
//   out = Σ_j softmax_j(q · k_j * scale) v_j
//
// Attend computes this in one pass over the keys (online softmax): it keeps
// a running maximum and normalizer per query head and rescales the partial
// output when the maximum grows, so no score array is ever materialized and
// each key and value row is read once for the whole query group.

#include <cstdint>
#include <optional>

#include "rml/core/thread_pool.h"
#include "rml/llm/kernels.h"
#include "rml/llm/kv_cache.h"

namespace rml::llm {

struct AttentionShape {
  std::int64_t num_heads = 0;
  std::int64_t num_kv_heads = 0;
  std::int64_t head_dim = 0;
  std::optional<std::int64_t> sliding_window;
  float scale = 1.0f;
};

// The largest query group and head size Attend handles; its per-task state
// lives on the stack.
inline constexpr std::int64_t kMaxAttentionGroup = 16;
inline constexpr std::int64_t kMaxAttentionHeadDim = 512;

// `q` and `out` are [n, num_heads * head_dim]; positions start .. start + n - 1
// of `layer` must already be in `cache`. Parallel over (kv head, query) pairs;
// never allocates. `products` says whether a block of queries may round its own
// way or each must come out as it would alone.
void Attend(const AttentionShape& shape, const KvCache& cache, std::int64_t layer, const float* q,
            std::int64_t n, std::int64_t start, float* out, ThreadPool* pool,
            Products products = Products::kFastest);

// The definition: every score, then a softmax, then the weighted sum of values.
void AttendRef(const AttentionShape& shape, const KvCache& cache, std::int64_t layer,
               const float* q, std::int64_t n, std::int64_t start, float* out);

}  // namespace rml::llm

#endif  // RML_LLM_ATTENTION_H_

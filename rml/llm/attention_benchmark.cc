#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "benchmark/benchmark.h"
#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/attention.h"
#include "rml/llm/config.h"
#include "rml/llm/kv_cache.h"
#include "rml/random/philox.h"

namespace rml::llm {
namespace {

// One decode step of a Llama-3-8B layer (32 query heads over 8 kv heads of
// 128) at a context of state.range(0) tokens, on the calling thread.
template <bool kRef>
void BM_DecodeAttention(benchmark::State& state) {
  const std::int64_t context = state.range(0);
  ModelConfig config;
  config.num_layers = 1;
  config.num_heads = 32;
  config.num_kv_heads = 8;
  config.head_dim = 128;
  Expected<KvCache> cache = KvCache::Create(config, context);
  RML_CHECK(cache.has_value() && cache->Extend(context).ok(), "cache");
  random::Generator gen(1);
  for (std::int64_t j = 0; j < context; ++j) {
    for (std::int64_t d = 0; d < cache->kv_size(); ++d) {
      cache->Key(0, j)[d] = gen.NextNormal();
      cache->Value(0, j)[d] = gen.NextNormal();
    }
  }
  std::vector<float> q(32 * 128), out(32 * 128);
  for (float& v : q) v = gen.NextNormal();
  const AttentionShape shape{32, 8, 128, std::nullopt, 1.0f / std::sqrt(128.0f)};
  for (auto _ : state) {
    if (kRef) {
      AttendRef(shape, *cache, 0, q.data(), 1, context - 1, out.data());
    } else {
      Attend(shape, *cache, 0, q.data(), 1, context - 1, out.data(), nullptr);
    }
    benchmark::DoNotOptimize(out.data());
  }
  state.SetBytesProcessed(state.iterations() * context * 2 * cache->kv_size() *
                          static_cast<std::int64_t>(sizeof(float)));
}

BENCHMARK(BM_DecodeAttention<true>)->Name("AttendRef")->Arg(512)->Arg(4096);
BENCHMARK(BM_DecodeAttention<false>)->Name("Attend")->Arg(512)->Arg(4096);

}  // namespace
}  // namespace rml::llm

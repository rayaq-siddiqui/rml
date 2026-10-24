#include <cstdint>

#include "benchmark/benchmark.h"
#include "rml/core/thread_pool.h"

namespace rml {
namespace {

// About `iterations` dependent multiply-adds: compute with no memory traffic.
float Work(std::int64_t iterations, float seed) {
  float x = seed;
  for (std::int64_t i = 0; i < iterations; ++i) x = x * 0.999999f + 1e-7f;
  return x;
}

// One ParallelFor of `threads` equal tasks of pure compute, back to back: the
// time above one task's is the cost of handing work to the pool. Args:
// multiply-adds per task, threads.
void BM_ParallelForEqualTasks(benchmark::State& state) {
  const std::int64_t work = state.range(0);
  const int threads = static_cast<int>(state.range(1));
  ThreadPool pool(threads);
  for (auto _ : state) {
    pool.ParallelFor(0, threads, 1, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t t = begin; t < end; ++t) {
        benchmark::DoNotOptimize(Work(work, static_cast<float>(t)));
      }
    });
  }
}
BENCHMARK(BM_ParallelForEqualTasks)
    ->ArgsProduct({{0, 5000, 50000}, {1, 4}})
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);

}  // namespace
}  // namespace rml

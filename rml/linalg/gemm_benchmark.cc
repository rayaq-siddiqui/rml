#include <cstdint>
#include <random>
#include <vector>

#include "benchmark/benchmark.h"
#include "rml/core/thread_pool.h"
#include "rml/linalg/gemm.h"

namespace rml::linalg {
namespace {

struct Operands {
  explicit Operands(std::int64_t n)
      : a(static_cast<std::size_t>(n * n)),
        b(static_cast<std::size_t>(n * n)),
        c(static_cast<std::size_t>(n * n)) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& x : a) x = dist(rng);
    for (float& x : b) x = dist(rng);
  }
  std::vector<float> a, b, c;
};

void SetFlops(benchmark::State& state, std::int64_t n) {
  state.counters["GFLOP/s"] = benchmark::Counter(
      2.0 * static_cast<double>(n * n * n) * static_cast<double>(state.iterations()),
      benchmark::Counter::kIsRate, benchmark::Counter::kIs1000);
}

void BM_GemmRef(benchmark::State& state) {
  const std::int64_t n = state.range(0);
  Operands x(n);
  for (auto _ : state) {
    GemmRef(RowMajor(x.a.data(), n, n, n), RowMajor(x.b.data(), n, n, n), x.c.data(), n);
    benchmark::DoNotOptimize(x.c.data());
  }
  SetFlops(state, n);
}
BENCHMARK(BM_GemmRef)->Arg(64)->Arg(128)->Arg(256);

// Args: matrix size, threads.
void BM_Gemm(benchmark::State& state) {
  const std::int64_t n = state.range(0);
  ThreadPool pool(static_cast<int>(state.range(1)));
  Operands x(n);
  for (auto _ : state) {
    Gemm(RowMajor(x.a.data(), n, n, n), RowMajor(x.b.data(), n, n, n), x.c.data(), n, 1.0f, 0.0f,
         pool);
    benchmark::DoNotOptimize(x.c.data());
  }
  SetFlops(state, n);
}
BENCHMARK(BM_Gemm)
    ->ArgsProduct({{64, 256, 1024}, {1, 4}})
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);

// A single row times an n x n matrix, the decode-time shape. Args: n, threads.
void BM_Gemv(benchmark::State& state) {
  const std::int64_t n = state.range(0);
  ThreadPool pool(static_cast<int>(state.range(1)));
  Operands x(n);
  for (auto _ : state) {
    Gemm(RowMajor(x.a.data(), 1, n, n), RowMajor(x.b.data(), n, n, n), x.c.data(), n, 1.0f, 0.0f,
         pool);
    benchmark::DoNotOptimize(x.c.data());
  }
  state.counters["GB/s"] =
      benchmark::Counter(4.0 * static_cast<double>(n * n) * static_cast<double>(state.iterations()),
                         benchmark::Counter::kIsRate, benchmark::Counter::kIs1000);
}
BENCHMARK(BM_Gemv)
    ->ArgsProduct({{1024, 4096}, {1, 4}})
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);

// A few rows times a k x n matrix: a small batch through a linear layer.
// Args: rows, k, n, threads.
void BM_GemmFewRows(benchmark::State& state) {
  const std::int64_t m = state.range(0);
  const std::int64_t k = state.range(1);
  const std::int64_t n = state.range(2);
  ThreadPool pool(static_cast<int>(state.range(3)));
  std::vector<float> a(static_cast<std::size_t>(m * k), 0.5f);
  std::vector<float> b(static_cast<std::size_t>(k * n), 0.25f);
  std::vector<float> c(static_cast<std::size_t>(m * n));
  for (auto _ : state) {
    Gemm(RowMajor(a.data(), m, k, k), RowMajor(b.data(), k, n, n), c.data(), n, 1.0f, 0.0f, pool);
    benchmark::DoNotOptimize(c.data());
  }
  state.counters["GFLOP/s"] = benchmark::Counter(
      2.0 * static_cast<double>(m * k * n) * static_cast<double>(state.iterations()),
      benchmark::Counter::kIsRate, benchmark::Counter::kIs1000);
}
BENCHMARK(BM_GemmFewRows)
    ->ArgsProduct({{8}, {256}, {1024}, {1, 4}})
    ->ArgsProduct({{8}, {512}, {784}, {1, 4}})
    ->ArgsProduct({{4}, {1024}, {1024}, {1, 4}})
    ->ArgsProduct({{16, 32, 64}, {864}, {303}, {1}})
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);

// A recurrent step: a batch of hidden states times a weight packed once ahead
// of time. Args: rows, k, n, threads.
void BM_GemmPackedB(benchmark::State& state) {
  const std::int64_t m = state.range(0);
  const std::int64_t k = state.range(1);
  const std::int64_t n = state.range(2);
  ThreadPool pool(static_cast<int>(state.range(3)));
  std::vector<float> a(static_cast<std::size_t>(m * k), 0.5f);
  std::vector<float> b(static_cast<std::size_t>(k * n), 0.25f);
  std::vector<float> c(static_cast<std::size_t>(m * n));
  const PackedB packed(RowMajor(b.data(), k, n, n));
  for (auto _ : state) {
    GemmPackedB(RowMajor(a.data(), m, k, k), packed, c.data(), n, 1.0f, 0.0f, pool);
    benchmark::DoNotOptimize(c.data());
  }
  state.counters["GFLOP/s"] = benchmark::Counter(
      2.0 * static_cast<double>(m * k * n) * static_cast<double>(state.iterations()),
      benchmark::Counter::kIsRate, benchmark::Counter::kIs1000);
}
BENCHMARK(BM_GemmPackedB)
    ->ArgsProduct({{64}, {256}, {256, 1024, 4096}, {1, 2, 4}})
    ->Args({4096, 64, 1024, 1})
    ->Args({4096, 64, 1024, 4})
    ->UseRealTime()
    ->Unit(benchmark::kMicrosecond);

}  // namespace
}  // namespace rml::linalg

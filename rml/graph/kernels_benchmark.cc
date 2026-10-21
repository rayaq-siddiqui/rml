// Fast kernels against their scalar references on 1M-element tensors.

#include <cstdint>
#include <random>
#include <vector>

#include "benchmark/benchmark.h"
#include "rml/core/thread_pool.h"
#include "rml/graph/kernels.h"

namespace rml::graph::kernels {
namespace {

constexpr std::int64_t kRows = 1024;
constexpr std::int64_t kCols = 1024;

std::vector<float> Data() {
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  std::vector<float> v(static_cast<std::size_t>(kRows * kCols));
  for (float& x : v) x = dist(rng);
  return v;
}

void Elements(benchmark::State& state) {
  state.SetItemsProcessed(state.iterations() * kRows * kCols);
}

// Args: fast (0 or 1), threads.
template <Unary kOp>
void BM_Unary(benchmark::State& state) {
  const std::vector<float> x = Data();
  std::vector<float> y(x.size());
  ThreadPool pool(static_cast<int>(state.range(1)));
  for (auto _ : state) {
    if (state.range(0) != 0) {
      UnaryFast(kOp, x.data(), y.data(), kRows * kCols, pool);
    } else {
      UnaryRef(kOp, x.data(), y.data(), kRows * kCols);
    }
    benchmark::DoNotOptimize(y.data());
  }
  Elements(state);
}
BENCHMARK(BM_Unary<Unary::kExp>)->ArgsProduct({{0, 1}, {1, 4}})->UseRealTime();
BENCHMARK(BM_Unary<Unary::kTanh>)->ArgsProduct({{0, 1}, {1, 4}})->UseRealTime();
BENCHMARK(BM_Unary<Unary::kGeluTanh>)->ArgsProduct({{0, 1}, {1, 4}})->UseRealTime();
BENCHMARK(BM_Unary<Unary::kGeluErf>)->ArgsProduct({{0, 1}, {1, 4}})->UseRealTime();

void BM_Softmax(benchmark::State& state) {
  const std::vector<float> x = Data();
  std::vector<float> y(x.size());
  ThreadPool pool(static_cast<int>(state.range(1)));
  for (auto _ : state) {
    if (state.range(0) != 0) {
      SoftmaxFast(x.data(), y.data(), kRows, kCols, false, pool);
    } else {
      SoftmaxRef(x.data(), y.data(), kRows, kCols, false);
    }
    benchmark::DoNotOptimize(y.data());
  }
  Elements(state);
}
BENCHMARK(BM_Softmax)->ArgsProduct({{0, 1}, {1, 4}})->UseRealTime();

void BM_LayerNorm(benchmark::State& state) {
  const std::vector<float> x = Data();
  const std::vector<float> w(kCols, 1.0f), b(kCols, 0.0f);
  std::vector<float> y(x.size());
  ThreadPool pool(static_cast<int>(state.range(1)));
  for (auto _ : state) {
    if (state.range(0) != 0) {
      LayerNormFast(x.data(), w.data(), b.data(), y.data(), kRows, kCols, 1e-5f, pool);
    } else {
      LayerNormRef(x.data(), w.data(), b.data(), y.data(), kRows, kCols, 1e-5f);
    }
    benchmark::DoNotOptimize(y.data());
  }
  Elements(state);
}
BENCHMARK(BM_LayerNorm)->ArgsProduct({{0, 1}, {1, 4}})->UseRealTime();

void BM_BiasAdd(benchmark::State& state) {
  const std::vector<float> x = Data();
  const std::vector<float> bias(kCols, 0.5f);
  std::vector<float> y(x.size());
  ThreadPool pool(static_cast<int>(state.range(1)));
  for (auto _ : state) {
    if (state.range(0) != 0) {
      BinaryFast(Binary::kAdd, x.data(), Operand::kFull, bias.data(), Operand::kRow, y.data(),
                 kRows, kCols, pool);
    } else {
      BinaryRef(Binary::kAdd, x.data(), Operand::kFull, bias.data(), Operand::kRow, y.data(), kRows,
                kCols);
    }
    benchmark::DoNotOptimize(y.data());
  }
  Elements(state);
}
BENCHMARK(BM_BiasAdd)->ArgsProduct({{0, 1}, {1, 4}})->UseRealTime();

}  // namespace
}  // namespace rml::graph::kernels

#include <cstddef>
#include <cstdint>
#include <vector>

#include "benchmark/benchmark.h"
#include "rml/core/check.h"
#include "rml/quant/dot.h"
#include "rml/quant/ggml_type.h"
#include "rml/random/philox.h"

namespace rml::quant {
namespace {

// One 4096-element row against quantized activations: the inner loop of a
// decode-time matrix-vector product. Weight bytes are random, so the result is
// meaningless but the work is the real work. The activations are quantized
// from real numbers: random bytes would make some f32 scales subnormal, which
// x86 multiplies slowly.
template <GgmlType kType, bool kRef>
void BM_VecDot(benchmark::State& state) {
  constexpr std::int64_t kN = 4096;
  const GgmlType act = *DotActivationType(kType);
  random::Generator gen(1);
  std::vector<std::byte> w(kN / GgmlBlockElems(kType) * GgmlBlockBytes(kType));
  std::vector<std::byte> x(kN / GgmlBlockElems(act) * GgmlBlockBytes(act));
  for (std::byte& b : w) b = static_cast<std::byte>(gen.NextU32() & 0x3B);
  std::vector<float> values(kN);
  for (float& v : values) v = gen.NextNormal();
  RML_CHECK(QuantizeActivations(act, values, x).ok(), "bad activation size");
  for (auto _ : state) {
    benchmark::DoNotOptimize(kRef ? VecDotRef(kType, w.data(), x.data(), kN)
                                  : VecDot(kType, w.data(), x.data(), kN));
  }
  state.SetItemsProcessed(state.iterations() * kN);
  state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(w.size()));
}

// 16 rows of 4096 against 64 inputs: a slice of a prompt's product.
template <GgmlType kType>
void BM_PanelDots(benchmark::State& state) {
  if (!HasPanelDots(kType)) {
    state.SkipWithError("no panel kernel on this CPU");
    return;
  }
  constexpr std::int64_t kN = 4096;
  constexpr std::int64_t kInputs = 64;
  const GgmlType act = *DotActivationType(kType);
  random::Generator gen(1);
  const std::size_t row_bytes = kN / GgmlBlockElems(kType) * GgmlBlockBytes(kType);
  const std::size_t x_bytes = kN / GgmlBlockElems(act) * GgmlBlockBytes(act);
  std::vector<std::byte> w(kDotPanelRows * row_bytes);
  for (std::byte& b : w) b = static_cast<std::byte>(gen.NextU32() & 0x3B);
  std::vector<float> values(kInputs * kN);
  for (float& v : values) v = gen.NextNormal();
  std::vector<std::byte> x(kInputs * x_bytes);
  RML_CHECK(QuantizeActivations(act, values, x).ok(), "bad activation size");
  std::vector<float> out(kInputs * kDotPanelRows);
  for (auto _ : state) {
    PanelDots(kType, w.data(), row_bytes, kN, x.data(), x_bytes, kInputs, out.data());
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * kN * kInputs * kDotPanelRows);
}

BENCHMARK(BM_PanelDots<GgmlType::kQ8_0>)->Name("PanelDots/Q8_0");
BENCHMARK(BM_PanelDots<GgmlType::kQ4_0>)->Name("PanelDots/Q4_0");
BENCHMARK(BM_PanelDots<GgmlType::kQ4_K>)->Name("PanelDots/Q4_K");
BENCHMARK(BM_PanelDots<GgmlType::kQ5_K>)->Name("PanelDots/Q5_K");
BENCHMARK(BM_PanelDots<GgmlType::kQ6_K>)->Name("PanelDots/Q6_K");
BENCHMARK(BM_VecDot<GgmlType::kQ8_0, true>)->Name("VecDotRef/Q8_0");
BENCHMARK(BM_VecDot<GgmlType::kQ8_0, false>)->Name("VecDot/Q8_0");
BENCHMARK(BM_VecDot<GgmlType::kQ4_0, true>)->Name("VecDotRef/Q4_0");
BENCHMARK(BM_VecDot<GgmlType::kQ4_0, false>)->Name("VecDot/Q4_0");
BENCHMARK(BM_VecDot<GgmlType::kQ4_K, true>)->Name("VecDotRef/Q4_K");
BENCHMARK(BM_VecDot<GgmlType::kQ4_K, false>)->Name("VecDot/Q4_K");
BENCHMARK(BM_VecDot<GgmlType::kQ5_K, false>)->Name("VecDot/Q5_K");
BENCHMARK(BM_VecDot<GgmlType::kQ6_K, true>)->Name("VecDotRef/Q6_K");
BENCHMARK(BM_VecDot<GgmlType::kQ6_K, false>)->Name("VecDot/Q6_K");

}  // namespace
}  // namespace rml::quant

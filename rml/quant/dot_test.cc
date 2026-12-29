#include "rml/quant/dot.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/quant/blocks.h"
#include "rml/quant/dequantize.h"
#include "rml/quant/dot_x86.h"
#include "rml/quant/ggml_type.h"
#include "rml/random/philox.h"

namespace rml::quant {
namespace {

void PutHalf(std::byte* block, std::size_t offset, float value) {
  const Float16 h = Float16::FromFloat(value);
  std::memcpy(block + offset, &h, sizeof(h));
}

// `blocks` blocks of random bits, with every f16 scale replaced by a finite
// one so the dot product is a number.
std::vector<std::byte> RandomWeights(GgmlType type, std::size_t blocks, random::Generator& gen) {
  const std::size_t bytes = GgmlBlockBytes(type);
  std::vector<std::byte> data(blocks * bytes);
  for (std::byte& b : data) b = static_cast<std::byte>(gen.NextU32());
  for (std::size_t i = 0; i < blocks; ++i) {
    std::byte* block = data.data() + i * bytes;
    const float d = 0.01f + 0.05f * gen.NextFloat();
    switch (type) {
      case GgmlType::kQ8_0:
      case GgmlType::kQ4_0:
        PutHalf(block, 0, d);
        break;
      case GgmlType::kQ4_K:
      case GgmlType::kQ5_K:
        PutHalf(block, 0, d);
        PutHalf(block, 2, 0.5f * d);
        break;
      case GgmlType::kQ6_K:
        PutHalf(block, offsetof(BlockQ6_K, d), d);
        break;
      default:
        ADD_FAILURE() << "untested type";
    }
  }
  return data;
}

std::vector<float> RandomFloats(std::size_t n, random::Generator& gen) {
  std::vector<float> x(n);
  for (float& v : x) v = gen.NextNormal();
  return x;
}

std::vector<std::byte> Quantized(GgmlType type, std::span<const float> x) {
  std::vector<std::byte> out(x.size() / GgmlBlockElems(type) * GgmlBlockBytes(type));
  const Status s = QuantizeActivations(type, x, out);
  EXPECT_TRUE(s.ok()) << s.message();
  return out;
}

std::vector<float> Dequantized(GgmlType type, std::span<const std::byte> data, std::size_t n) {
  std::vector<float> out(n);
  const Status s = DequantizeRow(type, data, out);
  EXPECT_TRUE(s.ok()) << s.message();
  return out;
}

constexpr internal::X86Isa kX86Isas[] = {internal::X86Isa::kAvx2, internal::X86Isa::kAvx512Vnni,
                                         internal::X86Isa::kAmxInt8};

class VecDotTest : public ::testing::TestWithParam<GgmlType> {};

// The magnitude of a dot product's terms, which bounds the rounding of any
// order of summing them.
double Magnitude(GgmlType type, std::span<const std::byte> w, GgmlType act,
                 std::span<const std::byte> x, std::size_t n) {
  const std::vector<float> wf = Dequantized(type, w, n);
  const std::vector<float> xf = Dequantized(act, x, n);
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) sum += std::fabs(static_cast<double>(wf[i]) * xf[i]);
  return sum;
}

TEST_P(VecDotTest, KernelMatchesReference) {
  const GgmlType type = GetParam();
  const GgmlType act = *DotActivationType(type);
  random::Generator gen(7);
  for (std::size_t blocks : {1, 2, 3, 8, 17}) {
    const std::size_t n = blocks * GgmlBlockElems(type);
    const std::vector<std::byte> w = RandomWeights(type, blocks, gen);
    const std::vector<std::byte> x = Quantized(act, RandomFloats(n, gen));
    const auto in = static_cast<std::int64_t>(n);
    // The int32 block sums are the same; only f32 rounding may differ.
    const double tolerance = 1e-6 * Magnitude(type, w, act, x, n);
    const float expected = VecDotRef(type, w.data(), x.data(), in);
    EXPECT_NEAR(VecDot(type, w.data(), x.data(), in), expected, tolerance)
        << GgmlTypeName(type) << " x " << n;
    for (const auto isa : kX86Isas) {
      if (!internal::Supports(isa)) continue;
      EXPECT_NEAR(internal::VecDotX86(isa, type, w.data(), x.data(), in), expected, tolerance)
          << GgmlTypeName(type) << " x " << n << " on instruction set " << static_cast<int>(isa);
    }
  }
}

// Finite f16 scales and every other byte `byte`: at the ends of the range the
// intermediate sums are largest.
std::vector<std::byte> ExtremeWeights(GgmlType type, std::size_t blocks, unsigned byte) {
  random::Generator gen(5);
  std::vector<std::byte> w = RandomWeights(type, blocks, gen);
  const std::size_t bytes = GgmlBlockBytes(type);
  for (std::size_t i = 0; i < w.size(); ++i) {
    const std::size_t at = i % bytes;
    const bool scale = type == GgmlType::kQ6_K                              ? at >= bytes - 2
                       : type == GgmlType::kQ4_K || type == GgmlType::kQ5_K ? at < 4
                                                                            : at < 2;
    if (!scale) w[i] = static_cast<std::byte>(byte);
  }
  return w;
}

TEST_P(VecDotTest, ExtremeValuesDoNotOverflow) {
  const GgmlType type = GetParam();
  const GgmlType act = *DotActivationType(type);
  const std::size_t blocks = 2;
  const std::size_t n = blocks * GgmlBlockElems(type);
  const auto in = static_cast<std::int64_t>(n);
  for (const unsigned byte : {0x00U, 0x7FU, 0x80U, 0xFFU}) {
    const std::vector<std::byte> w = ExtremeWeights(type, blocks, byte);
    for (const float sign : {-1.0f, 1.0f}) {
      const std::vector<std::byte> x = Quantized(act, std::vector<float>(n, sign));
      const float expected = VecDotRef(type, w.data(), x.data(), in);
      const double tolerance = 1e-6 * Magnitude(type, w, act, x, n) + 1e-6;
      EXPECT_NEAR(VecDot(type, w.data(), x.data(), in), expected, tolerance)
          << GgmlTypeName(type) << " byte " << byte << " sign " << sign;
      for (const auto isa : kX86Isas) {
        if (!internal::Supports(isa)) continue;
        EXPECT_NEAR(internal::VecDotX86(isa, type, w.data(), x.data(), in), expected, tolerance)
            << GgmlTypeName(type) << " byte " << byte << " sign " << sign << " on instruction set "
            << static_cast<int>(isa);
      }
    }
  }
}

TEST_P(VecDotTest, ReferenceIsTheDotOfTheDequantizedRows) {
  const GgmlType type = GetParam();
  const GgmlType act = *DotActivationType(type);
  random::Generator gen(11);
  const std::size_t blocks = 4;
  const std::size_t n = blocks * GgmlBlockElems(type);
  const std::vector<std::byte> w = RandomWeights(type, blocks, gen);
  const std::vector<std::byte> x = Quantized(act, RandomFloats(n, gen));
  const std::vector<float> wf = Dequantized(type, w, n);
  const std::vector<float> xf = Dequantized(act, x, n);
  double expected = 0.0;
  double magnitude = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    expected += static_cast<double>(wf[i]) * xf[i];
    magnitude += std::fabs(static_cast<double>(wf[i]) * xf[i]);
  }
  const float got = VecDotRef(type, w.data(), x.data(), static_cast<std::int64_t>(n));
  EXPECT_NEAR(got, expected, 1e-5 * magnitude) << GgmlTypeName(type);
}

TEST_P(VecDotTest, ApproximatesTheFloatDotProduct) {
  const GgmlType type = GetParam();
  const GgmlType act = *DotActivationType(type);
  random::Generator gen(13);
  const std::size_t n = 8 * GgmlBlockElems(type);
  const std::vector<std::byte> w = RandomWeights(type, 8, gen);
  const std::vector<float> wf = Dequantized(type, w, n);
  const std::vector<float> xf = RandomFloats(n, gen);
  const std::vector<std::byte> x = Quantized(act, xf);
  double exact = 0.0;
  double magnitude = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    exact += static_cast<double>(wf[i]) * xf[i];
    magnitude += std::fabs(static_cast<double>(wf[i]) * xf[i]);
  }
  // Activation rounding is at most half a step of max|x| / 127 per element.
  const float got = VecDot(type, w.data(), x.data(), static_cast<std::int64_t>(n));
  EXPECT_NEAR(got, exact, 0.02 * magnitude) << GgmlTypeName(type);
}

TEST_P(VecDotTest, ZeroActivationsGiveZero) {
  const GgmlType type = GetParam();
  random::Generator gen(17);
  const std::size_t n = 2 * GgmlBlockElems(type);
  const std::vector<std::byte> w = RandomWeights(type, 2, gen);
  const std::vector<std::byte> x = Quantized(*DotActivationType(type), std::vector<float>(n, 0.0f));
  EXPECT_EQ(VecDot(type, w.data(), x.data(), static_cast<std::int64_t>(n)), 0.0f);
}

// One panel of `w` against `inputs` inputs on `isa`, checked against the
// reference.
void ExpectPanelMatches(internal::X86Isa isa, GgmlType type, std::span<const std::byte> w,
                        std::span<const std::byte> x, std::size_t inputs, std::size_t n) {
  const GgmlType act = *DotActivationType(type);
  const auto rows = static_cast<std::size_t>(kDotPanelRows);
  const std::size_t row_bytes = w.size() / rows;
  const std::size_t x_bytes = x.size() / inputs;
  std::vector<float> out(inputs * rows);
  internal::PanelDotsX86(isa, type, w.data(), row_bytes, static_cast<std::int64_t>(n), x.data(),
                         x_bytes, static_cast<std::int64_t>(inputs), out.data());
  for (std::size_t i = 0; i < inputs; ++i) {
    for (std::size_t r = 0; r < rows; ++r) {
      const std::span<const std::byte> wr = w.subspan(r * row_bytes, row_bytes);
      const std::span<const std::byte> xi = x.subspan(i * x_bytes, x_bytes);
      EXPECT_NEAR(out[i * rows + r],
                  VecDotRef(type, wr.data(), xi.data(), static_cast<std::int64_t>(n)),
                  1e-6 * Magnitude(type, wr, act, xi, n) + 1e-6)
          << GgmlTypeName(type) << " input " << i << " of " << inputs << " row " << r
          << " on instruction set " << static_cast<int>(isa);
    }
  }
}

TEST_P(VecDotTest, PanelMatchesReference) {
  const GgmlType type = GetParam();
  random::Generator gen(23);
  // More 32-element blocks than any kernel takes at once.
  const std::size_t blocks = GgmlBlockElems(type) == 32 ? 41 : 3;
  const std::size_t n = blocks * GgmlBlockElems(type);
  for (const auto isa : kX86Isas) {
    if (!internal::Supports(isa) || !internal::HasPanelDotsX86(isa, type)) continue;
    for (const std::size_t inputs : {1, 3, 4, 9, 16, 23, 60, 64, 85}) {
      const std::vector<std::byte> w = RandomWeights(type, 16 * blocks, gen);
      const std::vector<std::byte> x =
          Quantized(*DotActivationType(type), RandomFloats(inputs * n, gen));
      ExpectPanelMatches(isa, type, w, x, inputs, n);
    }
  }
}

TEST_P(VecDotTest, PanelExtremesDoNotOverflow) {
  const GgmlType type = GetParam();
  const std::size_t n = GgmlBlockElems(type);
  for (const auto isa : kX86Isas) {
    if (!internal::Supports(isa) || !internal::HasPanelDotsX86(isa, type)) continue;
    for (const unsigned byte : {0x00U, 0x7FU, 0x80U, 0xFFU}) {
      const std::vector<std::byte> w = ExtremeWeights(type, 16, byte);
      for (const float sign : {-1.0f, 1.0f}) {
        const std::vector<std::byte> x =
            Quantized(*DotActivationType(type), std::vector<float>(6 * n, sign));
        ExpectPanelMatches(isa, type, w, x, 6, n);
        ExpectPanelMatches(isa, type, w, std::span(x).first(x.size() / 6), 1, n);
      }
    }
  }
}

// PackedDots for inputs [first, first + count) of x on their own.
std::vector<float> Packed(GgmlType type, std::span<const std::byte> w, std::span<const std::byte> x,
                          std::size_t x_bytes, std::size_t first, std::size_t count,
                          std::int64_t n) {
  const GgmlType act = *DotActivationType(type);
  const auto inputs = static_cast<std::int64_t>(count);
  const std::size_t bytes = PackedInputBytes(act, n, inputs);
  std::vector<std::byte> buffer(bytes + 64);
  void* aligned = buffer.data();
  std::size_t room = buffer.size();
  std::align(64, bytes, aligned, room);
  auto* packed = static_cast<std::byte*>(aligned);
  PackInputs(act, x.data() + first * x_bytes, x_bytes, n, inputs, packed);
  std::vector<float> out(count * static_cast<std::size_t>(kPackedDotRows));
  PackedDots(type, w.data(), w.size() / static_cast<std::size_t>(kPackedDotRows), n, packed, inputs,
             out.data());
  return out;
}

void ExpectPackedMatches(GgmlType type, std::span<const std::byte> w, std::span<const std::byte> x,
                         std::size_t inputs, std::size_t n) {
  const GgmlType act = *DotActivationType(type);
  const auto rows = static_cast<std::size_t>(kPackedDotRows);
  const std::size_t row_bytes = w.size() / rows;
  const std::size_t x_bytes = x.size() / inputs;
  const auto cols = static_cast<std::int64_t>(n);
  const std::vector<float> all = Packed(type, w, x, x_bytes, 0, inputs, cols);
  for (std::size_t i = 0; i < inputs; ++i) {
    const std::vector<float> alone = Packed(type, w, x, x_bytes, i, 1, cols);
    const std::span<const std::byte> xi = x.subspan(i * x_bytes, x_bytes);
    for (std::size_t r = 0; r < rows; ++r) {
      const std::span<const std::byte> wr = w.subspan(r * row_bytes, row_bytes);
      EXPECT_NEAR(all[i * rows + r], VecDotRef(type, wr.data(), xi.data(), cols),
                  1e-6 * Magnitude(type, wr, act, xi, n) + 1e-6)
          << GgmlTypeName(type) << " input " << i << " of " << inputs << " row " << r;
      EXPECT_EQ(all[i * rows + r], alone[r])
          << GgmlTypeName(type) << " input " << i << " row " << r;
    }
  }
}

TEST_P(VecDotTest, PackedMatchesReferenceForAnyBatch) {
  const GgmlType type = GetParam();
  if (!HasPackedDots(type)) GTEST_SKIP() << "no packed kernel";
  random::Generator gen(31);
  constexpr std::size_t kBlocks = 3;
  const std::size_t n = kBlocks * GgmlBlockElems(type);
  for (const std::size_t inputs : {1, 2, 7, 15, 16, 17, 40, 128}) {
    const std::vector<std::byte> w =
        RandomWeights(type, static_cast<std::size_t>(kPackedDotRows) * kBlocks, gen);
    const std::vector<std::byte> x =
        Quantized(*DotActivationType(type), RandomFloats(inputs * n, gen));
    ExpectPackedMatches(type, w, x, inputs, n);
  }
}

TEST_P(VecDotTest, PackedExtremesDoNotOverflow) {
  const GgmlType type = GetParam();
  if (!HasPackedDots(type)) GTEST_SKIP() << "no packed kernel";
  const std::size_t n = GgmlBlockElems(type);
  for (const unsigned byte : {0x00U, 0x7FU, 0x80U, 0xFFU}) {
    const std::vector<std::byte> w =
        ExtremeWeights(type, static_cast<std::size_t>(kPackedDotRows), byte);
    for (const float sign : {-1.0f, 1.0f}) {
      const std::vector<std::byte> x =
          Quantized(*DotActivationType(type), std::vector<float>(5 * n, sign));
      ExpectPackedMatches(type, w, x, 5, n);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Types, VecDotTest,
                         ::testing::Values(GgmlType::kQ8_0, GgmlType::kQ4_0, GgmlType::kQ4_K,
                                           GgmlType::kQ5_K, GgmlType::kQ6_K),
                         [](const auto& p) { return std::string(GgmlTypeName(p.param)); });

TEST(DotActivationTypeTest, PairsWeightsWithActivationBlocks) {
  EXPECT_EQ(DotActivationType(GgmlType::kQ8_0), GgmlType::kQ8_0);
  EXPECT_EQ(DotActivationType(GgmlType::kQ4_0), GgmlType::kQ8_0);
  EXPECT_EQ(DotActivationType(GgmlType::kQ4_K), GgmlType::kQ8_K);
  EXPECT_EQ(DotActivationType(GgmlType::kQ6_K), GgmlType::kQ8_K);
  EXPECT_EQ(DotActivationType(GgmlType::kF32), std::nullopt);
  EXPECT_EQ(DotActivationType(GgmlType::kQ2_K), std::nullopt);
}

TEST(QuantizeRowQ8_KTest, RoundsToNearestStepAndSumsGroups) {
  random::Generator gen(3);
  const std::vector<float> x = RandomFloats(2 * kSuperBlock, gen);
  std::vector<BlockQ8_K> q(2);
  QuantizeRowQ8_K(x, q);
  for (std::size_t b = 0; b < q.size(); ++b) {
    for (std::size_t i = 0; i < kSuperBlock; ++i) {
      EXPECT_NEAR(q[b].d * q[b].qs[i], x[b * kSuperBlock + i], 0.5f * q[b].d + 1e-6f);
    }
    for (std::size_t g = 0; g < kSuperBlock / 16; ++g) {
      int sum = 0;
      for (std::size_t i = 0; i < 16; ++i) sum += q[b].qs[16 * g + i];
      EXPECT_EQ(q[b].bsums[g], sum);
    }
  }
}

// Halves round away from zero, and the largest value lands on 127.
TEST(QuantizeRowQ8_0Test, MatchesTheDefinition) {
  random::Generator gen(29);
  std::vector<float> x = RandomFloats(64 * kQuantBlock, gen);
  for (std::size_t i = 0; i < kQuantBlock; ++i) {
    x[i] = static_cast<float>(i) - 15.5f;
    x[kQuantBlock + i] = 0.0f;
  }
  x[0] = -127.0f;
  std::vector<BlockQ8_0> q(x.size() / kQuantBlock);
  QuantizeRowQ8_0(x, q);
  for (std::size_t b = 0; b < q.size(); ++b) {
    const float* xb = x.data() + b * kQuantBlock;
    float amax = 0.0f;
    for (std::size_t i = 0; i < kQuantBlock; ++i) amax = std::max(amax, std::fabs(xb[i]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    EXPECT_EQ(q[b].d.bits, Float16::FromFloat(d).bits) << b;
    for (std::size_t i = 0; i < kQuantBlock; ++i) {
      EXPECT_EQ(q[b].qs[i], std::lround(xb[i] * id)) << b << ", " << i;
    }
  }
}

TEST(QuantizeActivationsTest, RejectsBadSizesAndTypes) {
  std::vector<float> x(64);
  std::vector<std::byte> out(2 * sizeof(BlockQ8_0));
  EXPECT_TRUE(QuantizeActivations(GgmlType::kQ8_0, x, out).ok());
  EXPECT_FALSE(QuantizeActivations(GgmlType::kQ8_0, std::span<const float>(x).first(48), out).ok());
  EXPECT_FALSE(QuantizeActivations(GgmlType::kQ8_0, x, std::span<std::byte>(out).first(10)).ok());
  EXPECT_FALSE(QuantizeActivations(GgmlType::kQ4_0, x, out).ok());
  EXPECT_FALSE(QuantizeActivations(GgmlType::kQ8_K, x, out).ok());
}

}  // namespace
}  // namespace rml::quant

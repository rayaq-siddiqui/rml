#include "rml/quant/dot.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/quant/blocks.h"
#include "rml/quant/dequantize.h"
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

class VecDotTest : public ::testing::TestWithParam<GgmlType> {};

TEST_P(VecDotTest, KernelMatchesReference) {
  const GgmlType type = GetParam();
  const GgmlType act = *DotActivationType(type);
  random::Generator gen(7);
  for (std::size_t blocks : {1, 2, 3, 8, 17}) {
    const std::size_t n = blocks * GgmlBlockElems(type);
    const std::vector<std::byte> w = RandomWeights(type, blocks, gen);
    const std::vector<std::byte> x = Quantized(act, RandomFloats(n, gen));
    const auto in = static_cast<std::int64_t>(n);
    // Same int32 block sums, same float combination: equal up to the
    // compiler's freedom to contract the combination into fused multiply-adds.
    EXPECT_FLOAT_EQ(VecDot(type, w.data(), x.data(), in), VecDotRef(type, w.data(), x.data(), in))
        << GgmlTypeName(type) << " x " << n;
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

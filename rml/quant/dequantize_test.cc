#include "rml/quant/dequantize.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/quant/blocks.h"
#include "rml/quant/ggml_type.h"
#include "rml/random/philox.h"

namespace rml::quant {
namespace {

const nlohmann::json& Fixture() {
  static const nlohmann::json fixture = [] {
    std::ifstream in("rml/quant/testdata/gguf_quants.json");
    return nlohmann::json::parse(in);
  }();
  return fixture;
}

std::vector<std::byte> FromHex(const std::string& hex) {
  std::vector<std::byte> out(hex.size() / 2);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<std::byte>(std::stoi(hex.substr(2 * i, 2), nullptr, 16));
  }
  return out;
}

std::string ToHex(std::span<const std::byte> bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out;
  for (std::byte b : bytes) {
    out += kDigits[std::to_integer<int>(b) >> 4];
    out += kDigits[std::to_integer<int>(b) & 0xF];
  }
  return out;
}

GgmlType TypeNamed(const std::string& name) {
  for (std::uint32_t t = 0; t < 64; ++t) {
    if (GgmlTypeIsKnown(t) && GgmlTypeName(static_cast<GgmlType>(t)) == name) {
      return static_cast<GgmlType>(t);
    }
  }
  ADD_FAILURE() << "unknown type " << name;
  return GgmlType::kF32;
}

class DequantizeFixtureTest : public testing::TestWithParam<std::string> {};

TEST_P(DequantizeFixtureTest, MatchesGgufPy) {
  const nlohmann::json& entry = Fixture()["dequantize"][GetParam()];
  const std::vector<std::byte> bytes = FromHex(entry["bytes"].get<std::string>());
  const auto expected = entry["values"].get<std::vector<float>>();
  std::vector<float> actual(expected.size());
  ASSERT_TRUE(DequantizeRow(TypeNamed(GetParam()), bytes, actual).ok());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    // Both sides multiply the same f32 factors, possibly in another order.
    EXPECT_NEAR(actual[i], expected[i], 1e-6f + 1e-6f * std::fabs(expected[i])) << "element " << i;
  }
}

INSTANTIATE_TEST_SUITE_P(AllTypes, DequantizeFixtureTest,
                         testing::Values("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K",
                                         "Q4_K", "Q5_K", "Q6_K"));

TEST(QuantizeTest, Q8_0MatchesGgufPy) {
  const nlohmann::json& entry = Fixture()["quantize"]["Q8_0"];
  const auto values = entry["values"].get<std::vector<float>>();
  std::vector<BlockQ8_0> blocks(values.size() / kQuantBlock);
  QuantizeRowQ8_0(values, blocks);
  EXPECT_EQ(ToHex(std::as_bytes(std::span(blocks))), entry["bytes"].get<std::string>());
}

TEST(QuantizeTest, Q4_0MatchesGgufPy) {
  const nlohmann::json& entry = Fixture()["quantize"]["Q4_0"];
  const auto values = entry["values"].get<std::vector<float>>();
  std::vector<BlockQ4_0> blocks(values.size() / kQuantBlock);
  QuantizeRowQ4_0(values, blocks);
  EXPECT_EQ(ToHex(std::as_bytes(std::span(blocks))), entry["bytes"].get<std::string>());
}

TEST(QuantizeTest, RoundTripErrorIsWithinHalfAStep) {
  std::vector<float> x(64);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.37f) * 3;
  std::vector<BlockQ8_0> q8(2);
  QuantizeRowQ8_0(x, q8);
  std::vector<float> y(x.size());
  ASSERT_TRUE(DequantizeRow(GgmlType::kQ8_0, std::as_bytes(std::span(q8)), y).ok());
  for (std::size_t i = 0; i < x.size(); ++i) {
    // Half a step, plus the f16 rounding of the scale times the largest q.
    const float d = q8[i / kQuantBlock].d.ToFloat();
    EXPECT_NEAR(y[i], x[i], d / 2 + 127 * d * 1e-3f) << i;
  }
}

TEST(DequantizeTest, FloatTypes) {
  const std::vector<Float16> half = {Float16::FromFloat(1.5f), Float16::FromFloat(-2.0f)};
  std::vector<float> out(2);
  ASSERT_TRUE(DequantizeRow(GgmlType::kF16, std::as_bytes(std::span(half)), out).ok());
  EXPECT_EQ(out, (std::vector<float>{1.5f, -2.0f}));
  const std::vector<BFloat16> bf = {BFloat16::FromFloat(0.25f), BFloat16::FromFloat(-8.0f)};
  ASSERT_TRUE(DequantizeRow(GgmlType::kBF16, std::as_bytes(std::span(bf)), out).ok());
  EXPECT_EQ(out, (std::vector<float>{0.25f, -8.0f}));
}

TEST(DequantizeTest, Q8_KAndQ8_1) {
  BlockQ8_K k{};
  k.d = 0.5f;
  for (std::size_t i = 0; i < kSuperBlock; ++i) k.qs[i] = static_cast<std::int8_t>(i % 200 - 100);
  std::vector<float> out(kSuperBlock);
  ASSERT_TRUE(DequantizeRow(GgmlType::kQ8_K, std::as_bytes(std::span(&k, 1)), out).ok());
  EXPECT_FLOAT_EQ(out[0], -50.0f);
  EXPECT_FLOAT_EQ(out[255], 0.5f * (255 % 200 - 100));

  BlockQ8_1 one{};
  one.d = Float16::FromFloat(0.25f);
  one.qs[3] = -4;
  std::vector<float> small(kQuantBlock);
  ASSERT_TRUE(DequantizeRow(GgmlType::kQ8_1, std::as_bytes(std::span(&one, 1)), small).ok());
  EXPECT_FLOAT_EQ(small[3], -1.0f);
  EXPECT_FLOAT_EQ(small[4], 0.0f);
}

TEST(DequantizeTest, TensorAndErrors) {
  const nlohmann::json& entry = Fixture()["dequantize"]["Q4_K"];
  const std::vector<std::byte> bytes = FromHex(entry["bytes"].get<std::string>());
  Expected<Tensor> t = Dequantize(GgmlType::kQ4_K, bytes, Shape({2, 256}));
  ASSERT_TRUE(t.has_value());
  EXPECT_FLOAT_EQ(t->At<float>({1, 7}), entry["values"][256 + 7].get<float>());

  EXPECT_FALSE(Dequantize(GgmlType::kQ4_K, bytes, Shape({1, 256})).has_value());
  EXPECT_FALSE(Dequantize(GgmlType::kQ4_K, bytes, Shape({2, 128})).has_value());
  std::vector<float> out(4);
  const std::vector<std::byte> ints(16);
  EXPECT_EQ(DequantizeRow(GgmlType::kI32, ints, out).code(), StatusCode::kUnsupported);
  EXPECT_EQ(DequantizeRow(static_cast<GgmlType>(99), ints, out).code(),
            StatusCode::kInvalidArgument);
}

TEST(RequantizeTest, StaysWithinAStepOfTheOriginal) {
  std::vector<float> x(32 * 40);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = std::sin(static_cast<float>(i * i)) * static_cast<float>(i / 32);
  }
  std::vector<BlockQ8_0> q8(40);
  QuantizeRowQ8_0(x, q8);
  std::vector<BlockQ4_0> q4(40);
  RequantizeQ8_0ToQ4_0(std::as_bytes(std::span(q8)), std::as_writable_bytes(std::span(q4)));
  std::vector<float> fine(x.size());
  std::vector<float> coarse(x.size());
  ASSERT_TRUE(DequantizeRow(GgmlType::kQ8_0, std::as_bytes(std::span(q8)), fine).ok());
  ASSERT_TRUE(DequantizeRow(GgmlType::kQ4_0, std::as_bytes(std::span(q4)), coarse).ok());
  for (std::size_t i = 0; i < x.size(); ++i) {
    const float step = std::fabs(q4[i / 32].d.ToFloat());
    EXPECT_NEAR(coarse[i], fine[i], 1.01f * step) << i;
  }
}

TEST(RequantizeTest, Q4KIsCloserThanItsSteps) {
  random::Generator gen(7);
  std::vector<float> x(256 * 24);
  for (std::size_t i = 0; i < x.size(); ++i) {
    // Every eighth sub-block positive, so that its minimum is 0; one all zero.
    const float v = gen.NextNormal() * static_cast<float>(1 + i / 256);
    x[i] = i / 32 == 5 ? 0.0f : i / 32 % 8 == 3 ? std::fabs(v) : v;
  }
  std::vector<BlockQ8_0> q8(x.size() / 32);
  QuantizeRowQ8_0(x, q8);
  std::vector<BlockQ4_K> q4(x.size() / 256);
  RequantizeQ8_0ToQ4_K(std::as_bytes(std::span(q8)), std::as_writable_bytes(std::span(q4)));
  std::vector<float> fine(x.size());
  std::vector<float> coarse(x.size());
  ASSERT_TRUE(DequantizeRow(GgmlType::kQ8_0, std::as_bytes(std::span(q8)), fine).ok());
  ASSERT_TRUE(DequantizeRow(GgmlType::kQ4_K, std::as_bytes(std::span(q4)), coarse).ok());
  double error = 0.0;
  double power = 0.0;
  for (std::size_t j = 0; j < x.size(); j += 32) {
    const auto [min, max] = std::minmax_element(&fine[j], &fine[j] + 32);
    const float step = (std::max(*max, 0.0f) - std::min(*min, 0.0f)) / 15.0f;
    for (std::size_t i = j; i < j + 32; ++i) {
      EXPECT_NEAR(coarse[i], fine[i], 1.6f * step + 1e-6f) << i;
      error += std::pow(coarse[i] - fine[i], 2.0);
      power += std::pow(fine[i], 2.0);
    }
  }
  // Rounding to steps of about 4.2 / 15 deviations loses 0.0065 of the power.
  EXPECT_LT(error / power, 0.0075);
}

}  // namespace
}  // namespace rml::quant

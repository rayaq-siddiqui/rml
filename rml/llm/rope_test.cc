#include "rml/llm/rope.h"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/status.h"
#include "rml/llm/config.h"

namespace rml::llm {
namespace {

ModelConfig Config(std::int64_t head_dim, float theta = 10000.0f) {
  ModelConfig config;
  config.head_dim = head_dim;
  config.rope_theta = theta;
  return config;
}

std::vector<float> Rotated(const Rope& rope, std::vector<float> x, std::int64_t position) {
  const auto half = static_cast<std::size_t>(rope.head_dim() / 2);
  std::vector<float> cos(half), sin(half);
  rope.Angles(position, cos, sin);
  rope.Apply(x.data(), static_cast<std::int64_t>(x.size()) / rope.head_dim(), cos, sin);
  return x;
}

float Dot(const std::vector<float>& a, const std::vector<float>& b) {
  float sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
  return sum;
}

TEST(RopeTest, FrequenciesFollowTheta) {
  Expected<Rope> rope = Rope::Create(Config(8, 100.0f), RopeStyle::kHalf);
  ASSERT_TRUE(rope.has_value());
  EXPECT_EQ(rope->inv_freq().size(), 4u);
  EXPECT_FLOAT_EQ(rope->inv_freq()[0], 1.0f);
  EXPECT_FLOAT_EQ(rope->inv_freq()[1], 1.0f / std::sqrt(10.0f));
  EXPECT_FLOAT_EQ(rope->inv_freq()[2], 0.1f);
}

TEST(RopeTest, HalfStyleRotatesDimensionsHalfApart) {
  Expected<Rope> rope = Rope::Create(Config(4, 1.0f), RopeStyle::kHalf);
  ASSERT_TRUE(rope.has_value());
  // theta = 1 makes every pair turn one radian per position.
  const std::vector<float> x = Rotated(*rope, {1, 0, 0, 2}, 1);
  EXPECT_NEAR(x[0], std::cos(1.0f), 1e-6);
  EXPECT_NEAR(x[2], std::sin(1.0f), 1e-6);
  EXPECT_NEAR(x[1], -2 * std::sin(1.0f), 1e-6);
  EXPECT_NEAR(x[3], 2 * std::cos(1.0f), 1e-6);
}

TEST(RopeTest, InterleavedStyleMatchesHalfStyleOnPermutedHeads) {
  ModelConfig config = Config(8);
  Expected<Rope> half = Rope::Create(config, RopeStyle::kHalf);
  Expected<Rope> interleaved = Rope::Create(config, RopeStyle::kInterleaved);
  ASSERT_TRUE(half.has_value() && interleaved.has_value());
  const std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4, -5, -6, -7, -8};
  // Interleave each head: (x0, x4, x1, x5, ...).
  const auto interleave = [](const std::vector<float>& v) {
    std::vector<float> out(v.size());
    for (std::size_t h = 0; h < v.size(); h += 8) {
      for (std::size_t i = 0; i < 4; ++i) {
        out[h + 2 * i] = v[h + i];
        out[h + 2 * i + 1] = v[h + i + 4];
      }
    }
    return out;
  };
  const std::vector<float> a = interleave(Rotated(*half, x, 7));
  const std::vector<float> b = Rotated(*interleaved, interleave(x), 7);
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_FLOAT_EQ(a[i], b[i]) << i;
  }
}

TEST(RopeTest, ScoresDependOnlyOnDistance) {
  Expected<Rope> rope = Rope::Create(Config(8), RopeStyle::kHalf);
  ASSERT_TRUE(rope.has_value());
  const std::vector<float> q = {0.5f, -1, 2, 0.25f, 1, 1, -0.5f, 3};
  const std::vector<float> k = {1, 2, -1, 0.5f, 0, 1, 2, -2};
  const float near = Dot(Rotated(*rope, q, 5), Rotated(*rope, k, 2));
  const float far = Dot(Rotated(*rope, q, 105), Rotated(*rope, k, 102));
  EXPECT_NEAR(near, far, 1e-4);
  EXPECT_NEAR(Dot(Rotated(*rope, q, 9), Rotated(*rope, q, 9)), Dot(q, q), 1e-4);
}

TEST(RopeTest, LinearScalingDividesEveryFrequency) {
  ModelConfig config = Config(8);
  config.rope_scaling.type = RopeScalingType::kLinear;
  config.rope_scaling.factor = 4;
  Expected<Rope> rope = Rope::Create(config, RopeStyle::kHalf);
  ASSERT_TRUE(rope.has_value());
  EXPECT_FLOAT_EQ(rope->inv_freq()[0], 0.25f);
  EXPECT_FLOAT_EQ(rope->inv_freq()[2], 0.01f / 4);
}

TEST(RopeTest, Llama3KeepsHighFrequenciesAndDividesLowOnes) {
  ModelConfig config = Config(128, 500000.0f);
  config.rope_scaling = {.type = RopeScalingType::kLlama3,
                         .factor = 8,
                         .original_max_position = 8192,
                         .low_freq_factor = 1,
                         .high_freq_factor = 4};
  Expected<Rope> scaled = Rope::Create(config, RopeStyle::kHalf);
  Expected<Rope> plain = Rope::Create(Config(128, 500000.0f), RopeStyle::kHalf);
  ASSERT_TRUE(scaled.has_value() && plain.has_value());
  for (std::size_t i = 0; i < 64; ++i) {
    const float f = plain->inv_freq()[i];
    const float wavelen = 2 * std::numbers::pi_v<float> / f;
    if (wavelen < 8192.0f / 4) {
      EXPECT_FLOAT_EQ(scaled->inv_freq()[i], f) << i;
    } else if (wavelen > 8192.0f) {
      EXPECT_FLOAT_EQ(scaled->inv_freq()[i], f / 8) << i;
    } else {
      EXPECT_LT(scaled->inv_freq()[i], f) << i;
      EXPECT_GT(scaled->inv_freq()[i], f / 8) << i;
    }
  }
}

TEST(RopeTest, FrequencyFactorsDivide) {
  ModelConfig config = Config(4, 1.0f);
  config.rope_scaling.type = RopeScalingType::kFrequencyFactors;
  const std::vector<float> factors = {2, 4};
  Expected<Rope> rope = Rope::Create(config, RopeStyle::kHalf, factors);
  ASSERT_TRUE(rope.has_value());
  EXPECT_FLOAT_EQ(rope->inv_freq()[0], 0.5f);
  EXPECT_FLOAT_EQ(rope->inv_freq()[1], 0.25f);
  EXPECT_EQ(Rope::Create(config, RopeStyle::kHalf).status().code(), StatusCode::kInvalidArgument);
}

TEST(RopeTest, YarnInterpolatesSlowPairsAndScalesMagnitude) {
  ModelConfig config = Config(64, 1000000.0f);
  config.rope_scaling = {.type = RopeScalingType::kYarn,
                         .factor = 4,
                         .original_max_position = 32768,
                         .beta_fast = 32,
                         .beta_slow = 1};
  Expected<Rope> scaled = Rope::Create(config, RopeStyle::kHalf);
  Expected<Rope> plain = Rope::Create(Config(64, 1000000.0f), RopeStyle::kHalf);
  ASSERT_TRUE(scaled.has_value() && plain.has_value());
  EXPECT_FLOAT_EQ(scaled->inv_freq()[0], plain->inv_freq()[0]);
  EXPECT_FLOAT_EQ(scaled->inv_freq()[31], plain->inv_freq()[31] / 4);
  EXPECT_FLOAT_EQ(scaled->attention_factor(), 0.1f * std::log(4.0f) + 1);
}

TEST(RopeTest, RejectsOddHeadDim) {
  EXPECT_EQ(Rope::Create(Config(7), RopeStyle::kHalf).status().code(),
            StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::llm

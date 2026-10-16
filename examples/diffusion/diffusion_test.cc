#include "examples/diffusion/diffusion.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

TEST(NoiseScheduleTest, AlphaBarIsTheRunningProductOfOneMinusBeta) {
  const NoiseSchedule schedule = LinearNoiseSchedule(100, 1e-4f, 0.1f);
  ASSERT_EQ(schedule.steps(), 100);
  EXPECT_FLOAT_EQ(schedule.betas.front(), 1e-4f);
  EXPECT_FLOAT_EQ(schedule.betas.back(), 0.1f);
  double product = 1;
  for (std::size_t t = 0; t < 100; ++t) {
    product *= 1 - static_cast<double>(schedule.betas[t]);
    EXPECT_NEAR(schedule.alpha_bars[t], product, 1e-6) << t;
    if (t > 0) {
      EXPECT_LT(schedule.alpha_bars[t], schedule.alpha_bars[t - 1]);
    }
  }
  // The last step leaves almost no signal, so x_T is close to N(0, I).
  EXPECT_LT(schedule.alpha_bars.back(), 0.01f);
}

TEST(NoiseScheduleDeathTest, RejectsBadBetas) {
  EXPECT_DEATH(LinearNoiseSchedule(1, 1e-4f, 0.1f), "two steps");
  EXPECT_DEATH(LinearNoiseSchedule(10, 0.2f, 0.1f), "betas");
  EXPECT_DEATH(LinearNoiseSchedule(10, 0.1f, 1.0f), "betas");
}

TEST(AddNoiseTest, MixesSignalAndNoiseByAlphaBar) {
  const NoiseSchedule schedule = LinearNoiseSchedule(10, 0.05f, 0.3f);
  constexpr std::int64_t kRows = 20000;
  const Tensor x0 = Tensor::Full(Shape{kRows, 1}, 2.0f);
  random::Generator gen(3);
  const Tensor eps = random::Normal(Shape{kRows, 1}, gen);
  const Tensor timesteps = Tensor::Full(Shape{kRows}, 6, DType::kI32);
  const Tensor xt = AddNoise(schedule, x0, eps, timesteps);
  const float alpha_bar = schedule.alpha_bars[6];
  EXPECT_NEAR(xt.data<float>()[0],
              std::sqrt(alpha_bar) * 2 + std::sqrt(1 - alpha_bar) * eps.data<float>()[0], 1e-6f);
  double sum = 0;
  double sum_sq = 0;
  for (std::int64_t i = 0; i < kRows; ++i) {
    sum += xt.data<float>()[i];
    sum_sq += static_cast<double>(xt.data<float>()[i]) * xt.data<float>()[i];
  }
  const double mean = sum / kRows;
  EXPECT_NEAR(mean, 2 * std::sqrt(alpha_bar), 0.02);
  EXPECT_NEAR(sum_sq / kRows - mean * mean, 1 - alpha_bar, 0.02);
}

TEST(TimestepEmbeddingTest, IsSinesThenCosines) {
  const std::vector<std::int32_t> values = {0, 7};
  const Tensor timesteps = Tensor::FromValues<std::int32_t>(Shape{2}, values);
  const Tensor embedding = TimestepEmbedding(timesteps, 4);
  ASSERT_EQ(embedding.shape(), (Shape{2, 4}));
  const std::vector<float> zero = {0, 0, 1, 1};
  const std::vector<float> seven = {std::sin(7.0f), std::sin(0.07f), std::cos(7.0f),
                                    std::cos(0.07f)};
  for (std::int64_t k = 0; k < 4; ++k) {
    EXPECT_NEAR(embedding.At<float>({0, k}), zero[static_cast<std::size_t>(k)], 1e-6f) << k;
    EXPECT_NEAR(embedding.At<float>({1, k}), seven[static_cast<std::size_t>(k)], 1e-6f) << k;
  }
}

TEST(RingDataTest, EveryModeGetsAboutAnEighthOfThePoints) {
  constexpr std::int64_t kPoints = 8000;
  const Tensor points = MakeRingData(kPoints, 5);
  std::vector<std::int64_t> counts(kRingModes);
  std::int64_t near = 0;
  for (std::int64_t i = 0; i < kPoints; ++i) {
    const std::int64_t mode = NearestRingMode(points.At<float>({i, 0}), points.At<float>({i, 1}));
    if (mode < 0) continue;
    ++near;
    ++counts[static_cast<std::size_t>(mode)];
  }
  // A 2-D Gaussian keeps 1 - exp(-9 / 2) = 98.9% of its mass within 3 sd.
  EXPECT_NEAR(static_cast<double>(near) / kPoints, 0.989, 0.005);
  for (const std::int64_t count : counts) EXPECT_NEAR(static_cast<double>(count), kPoints / 8, 100);
  EXPECT_EQ(NearestRingMode(0, kRingRadius), 2);
  EXPECT_EQ(NearestRingMode(0, 0), -1);
}

TEST(TrainDiffusionTest, SamplesLandOnEveryMode) {
  const DiffusionResult result = TrainDiffusion({});
  ASSERT_FALSE(result.epoch_loss.empty());
  EXPECT_LT(result.epoch_loss.back(), result.epoch_loss.front());
  // Across seeds 74 to 81% of samples land within 3 sd of a mode (the data
  // itself: 98.9%), against about 5% of the N(0, I) points the chain starts
  // from, and each mode gets 9 to 15% of them.
  EXPECT_GE(result.near_mode_fraction, 0.6f);
  EXPECT_LT(result.baseline_near_mode_fraction, 0.1f);
  ASSERT_EQ(result.mode_share.size(), static_cast<std::size_t>(kRingModes));
  for (const float share : result.mode_share) {
    EXPECT_GT(share, 0.06f);
    EXPECT_LT(share, 0.2f);
  }
}

}  // namespace
}  // namespace rml::examples

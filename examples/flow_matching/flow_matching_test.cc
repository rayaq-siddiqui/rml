#include "examples/flow_matching/flow_matching.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

#include "examples/diffusion/diffusion.h"
#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

TEST(InterpolatePathTest, RunsStraightFromNoiseToData) {
  const Tensor x0 = Tensor::FromValues<float>(Shape{3, 2}, std::vector<float>{1, 2, 1, 2, 1, 2});
  const Tensor x1 = Tensor::FromValues<float>(Shape{3, 2}, std::vector<float>{5, -2, 5, -2, 5, -2});
  const Tensor t = Tensor::FromValues<float>(Shape{3}, std::vector<float>{0, 0.25f, 1});
  const Tensor xt = InterpolatePath(x0, x1, t);
  const std::vector<float> expected = {1, 2, 2, 1, 5, -2};
  for (std::int64_t i = 0; i < 6; ++i) {
    EXPECT_FLOAT_EQ(xt.data<float>()[i], expected[static_cast<std::size_t>(i)]) << i;
  }
}

TEST(TimeFeaturesTest, IsSinesThenCosinesAtDoublingFrequencies) {
  const Tensor t = Tensor::FromValues<float>(Shape{2}, std::vector<float>{0, 0.3f});
  const Tensor features = TimeFeatures(t, 4);
  ASSERT_EQ(features.shape(), (Shape{2, 4}));
  const double pi = std::numbers::pi;
  const std::vector<double> zero = {0, 0, 1, 1};
  const std::vector<double> later = {std::sin(0.3 * pi), std::sin(0.6 * pi), std::cos(0.3 * pi),
                                     std::cos(0.6 * pi)};
  for (std::int64_t k = 0; k < 4; ++k) {
    EXPECT_NEAR(features.At<float>({0, k}), zero[static_cast<std::size_t>(k)], 1e-6) << k;
    EXPECT_NEAR(features.At<float>({1, k}), later[static_cast<std::size_t>(k)], 1e-6) << k;
  }
}

TEST(IntegrateEulerTest, AConstantFieldMovesEveryPointByTheVelocity) {
  const VelocityField shift = [](const Tensor& x, float) {
    Tensor v = Tensor::Empty(x.shape());
    for (std::int64_t i = 0; i < x.shape()[0]; ++i) {
      v.data<float>()[2 * i] = 3;
      v.data<float>()[2 * i + 1] = -1;
    }
    return v;
  };
  const Tensor x =
      IntegrateEuler(shift, Tensor::FromValues<float>(Shape{1, 2}, std::vector<float>{1, 1}), 7);
  EXPECT_NEAR(x.data<float>()[0], 4, 1e-5);
  EXPECT_NEAR(x.data<float>()[1], 0, 1e-5);
}

// For data that is a single point c, the optimal field is the velocity of the
// straight path still to go, (c - x) / (1 - t), and its last Euler step lands
// on c exactly whatever the step count.
TEST(IntegrateEulerTest, ThePointMassFieldReachesThePoint) {
  const VelocityField to_point = [](const Tensor& x, float t) {
    Tensor v = Tensor::Empty(x.shape());
    for (std::int64_t i = 0; i < x.shape()[0]; ++i) {
      v.data<float>()[2 * i] = (2 - x.data<float>()[2 * i]) / (1 - t);
      v.data<float>()[2 * i + 1] = (-1 - x.data<float>()[2 * i + 1]) / (1 - t);
    }
    return v;
  };
  random::Generator gen(4);
  for (const std::int64_t steps : {1, 3, 20}) {
    const Tensor x = IntegrateEuler(to_point, random::Normal(Shape{5, 2}, gen), steps);
    for (std::int64_t i = 0; i < 5; ++i) {
      EXPECT_NEAR(x.At<float>({i, 0}), 2, 1e-4) << steps;
      EXPECT_NEAR(x.At<float>({i, 1}), -1, 1e-4) << steps;
    }
  }
}

TEST(FlowMatchingDeathTest, RejectsBadArguments) {
  const Tensor x = Tensor::Zeros(Shape{2, 2});
  EXPECT_DEATH(InterpolatePath(x, Tensor::Zeros(Shape{2, 3}), Tensor::Zeros(Shape{2})), "same");
  EXPECT_DEATH(InterpolatePath(x, x, Tensor::Zeros(Shape{3})), "one time per row");
  EXPECT_DEATH(TimeFeatures(Tensor::Zeros(Shape{2}), 3), "even");
  EXPECT_DEATH(IntegrateEuler([](const Tensor& v, float) { return v; }, x, 0), "one step");
}

TEST(TrainFlowMatchingTest, ManyEulerStepsLandOnEveryMode) {
  const FlowMatchingResult result = TrainFlowMatching({});
  ASSERT_FALSE(result.epoch_loss.empty());
  EXPECT_LT(result.epoch_loss.back(), result.epoch_loss.front());
  ASSERT_EQ(result.near_mode_fraction.size(), 3u);
  // One Euler step moves each point by the average velocity at t = 0, which
  // points at the mean of the data, so samples bunch near the centre and
  // none reach a mode. Across seeds 4 steps put 41 to 48% of samples within
  // 3 sd of a mode and 32 steps 63 to 75% (the data itself: 98.9%).
  EXPECT_LT(result.near_mode_fraction[0], 0.02f);
  EXPECT_GT(result.near_mode_fraction[1], 0.25f);
  EXPECT_GE(result.near_mode_fraction[2], 0.5f);
  ASSERT_EQ(result.mode_share.size(), static_cast<std::size_t>(kRingModes));
  for (const float share : result.mode_share) {
    EXPECT_GT(share, 0.06f);
    EXPECT_LT(share, 0.2f);
  }
  EXPECT_EQ(result.samples.shape(), (Shape{2000, 2}));
}

}  // namespace
}  // namespace rml::examples

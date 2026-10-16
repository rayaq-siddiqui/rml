#include "examples/gan/gan.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/variable.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::examples {
namespace {

using autograd::Variable;

float Sigmoid(float x) { return 1 / (1 + std::exp(-x)); }

TEST(DiscriminatorLossTest, IsTwoLogTwoWhenTheDiscriminatorIsUnsure) {
  const Variable zeros(Tensor::Zeros(Shape{4, 1}));
  EXPECT_NEAR(DiscriminatorLoss(zeros, zeros).Item(), 2 * std::log(2.0), 1e-6);
}

TEST(DiscriminatorLossTest, MatchesTheFormulaAndItsGradient) {
  const std::vector<float> r = {2.0f, -0.5f};
  const std::vector<float> f = {0.3f, -1.5f};
  const Variable real(Tensor::FromValues<float>(Shape{2, 1}, r), /*requires_grad=*/true);
  const Variable fake(Tensor::FromValues<float>(Shape{2, 1}, f), /*requires_grad=*/true);
  const Variable loss = DiscriminatorLoss(real, fake);
  double expected = 0;
  for (std::size_t i = 0; i < 2; ++i) {
    expected -= std::log(Sigmoid(r[i])) / 2 + std::log(1 - Sigmoid(f[i])) / 2;
  }
  EXPECT_NEAR(loss.Item(), expected, 1e-5);
  loss.Backward();
  for (std::size_t i = 0; i < 2; ++i) {
    const auto row = static_cast<std::int64_t>(i);
    EXPECT_NEAR(real.grad().At<float>({row, 0}), (Sigmoid(r[i]) - 1) / 2, 1e-6f) << i;
    EXPECT_NEAR(fake.grad().At<float>({row, 0}), Sigmoid(f[i]) / 2, 1e-6f) << i;
  }
}

// Where D confidently rejects a sample, log(1 - s(f)) is nearly flat but the
// non-saturating -log s(f) still pushes G with a gradient close to -1.
TEST(GeneratorLossTest, KeepsAStrongGradientWhenRejected) {
  const Variable fake(Tensor::Full(Shape{1, 1}, -8.0f), /*requires_grad=*/true);
  const Variable loss = GeneratorLoss(fake);
  EXPECT_NEAR(loss.Item(), -std::log(Sigmoid(-8)), 1e-4);
  loss.Backward();
  EXPECT_NEAR(fake.grad().At<float>({0, 0}), Sigmoid(-8) - 1, 1e-6f);
  EXPECT_LT(Sigmoid(-8), 1e-3f);
}

TEST(TrainGanTest, SamplesReachTheRing) {
  const GanResult result = TrainGan({});
  ASSERT_FALSE(result.discriminator_loss.empty());
  EXPECT_EQ(result.samples.shape(), (Shape{2000, 2}));
  // With seed 0, 45% of samples land within 3 sd of a mode (seeds 1 to 3: 30
  // to 52%; the data: 98.9%). Every mode gets some, but one already takes 44%
  // of them: mode collapse beginning as the samples sharpen.
  EXPECT_GE(result.near_mode_fraction, 0.35f);
  EXPECT_GE(result.modes_covered, 7);
  // D stays well above 0, the loss of a discriminator that has won.
  EXPECT_GT(result.discriminator_loss.back(), 0.5f);

  ASSERT_EQ(result.snapshots.size(), 6u);
  EXPECT_EQ(result.snapshots.back().step, 3000);
  EXPECT_FLOAT_EQ(result.snapshots.back().near_mode_fraction, result.near_mode_fraction);
  EXPECT_GT(result.snapshots.back().near_mode_fraction,
            result.snapshots.front().near_mode_fraction);
}

}  // namespace
}  // namespace rml::examples

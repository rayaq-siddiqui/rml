#include "examples/ssm/ssm.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

Tensor Values(const Shape& shape, const std::vector<float>& values) {
  return Tensor::FromValues<float>(shape, values);
}

TEST(DiagonalScanTest, FollowsTheRecurrence) {
  const Tensor u = Values(Shape{1, 3, 2}, {1, 2, 3, 4, 5, 6});
  const Tensor a = Values(Shape{2}, {0.5f, 0.0f});
  const Tensor h = DiagonalScan(Variable(u), Variable(a)).value();
  ASSERT_EQ(h.shape(), (Shape{1, 3, 2}));
  EXPECT_FLOAT_EQ(h.At<float>({0, 0, 0}), 1);
  EXPECT_FLOAT_EQ(h.At<float>({0, 1, 0}), 3.5f);
  EXPECT_FLOAT_EQ(h.At<float>({0, 2, 0}), 6.75f);
  // a = 0 forgets everything: the state is just the latest input.
  EXPECT_FLOAT_EQ(h.At<float>({0, 2, 1}), 6);
}

// The linear recurrence and the convolution with (1, a, a^2, ...) are the
// same map; parallel SSM training relies on it.
TEST(DiagonalScanTest, EqualsTheConvolutionView) {
  random::Generator gen(7, /*stream=*/0);
  const Tensor u = random::Normal(Shape{3, 40, 5}, gen);
  const Tensor a = Values(Shape{5}, {0.0f, 0.3f, 0.9f, 0.99f, 1.0f});
  const Tensor scan = DiagonalScan(Variable(u), Variable(a)).value();
  const Tensor conv = DiagonalConvolution(u, a);
  for (std::int64_t i = 0; i < scan.numel(); ++i) {
    EXPECT_NEAR(scan.data<float>()[i], conv.data<float>()[i], 1e-4f) << i;
  }
}

TEST(DiagonalScanTest, DecayGradientMatchesFiniteDifferences) {
  random::Generator gen(8, /*stream=*/0);
  const Tensor u = random::Normal(Shape{2, 12, 3}, gen);
  const Tensor weights = random::Normal(Shape{2, 12, 3}, gen);
  const std::vector<float> decays = {0.2f, 0.7f, 0.95f};
  auto loss = [&](const Variable& a) {
    return autograd::SumAll(autograd::Mul(DiagonalScan(Variable(u), a), Variable(weights)));
  };
  const Variable a(Tensor::FromValues<float>(Shape{3}, decays), /*requires_grad=*/true);
  loss(a).Backward();
  constexpr float kStep = 1e-3f;
  for (std::int64_t c = 0; c < 3; ++c) {
    std::vector<float> plus = decays;
    std::vector<float> minus = decays;
    plus[static_cast<std::size_t>(c)] += kStep;
    minus[static_cast<std::size_t>(c)] -= kStep;
    const double numeric = (loss(Variable(Tensor::FromValues<float>(Shape{3}, plus))).Item() -
                            loss(Variable(Tensor::FromValues<float>(Shape{3}, minus))).Item()) /
                           (2 * kStep);
    EXPECT_NEAR(a.grad().At<float>({c}), numeric, 2e-2 * (1 + std::abs(numeric))) << c;
  }
}

TEST(TrainSsmTest, LearnsTheAddingProblem) {
  const SsmResult result =
      TrainSsm({.length = 50, .train_size = 4000, .test_size = 500, .epochs = 5});
  ASSERT_EQ(result.epoch_loss.size(), 5u);
  // Seeds 0 to 2 reach 0.001 to 0.005, far under the 1/6 of predicting the
  // mean; the full run in main stretches the sequences to 200 steps.
  EXPECT_LT(result.test_mse, 0.02f);
  ASSERT_EQ(result.decays.size(), 16u);
  EXPECT_GT(result.decays.front(), 0.0f);
  EXPECT_LT(result.decays.back(), 1.0f);
}

}  // namespace
}  // namespace rml::examples

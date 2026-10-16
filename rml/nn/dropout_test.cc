#include "rml/nn/dropout.h"

#include <cstdint>

#include "gtest/gtest.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::nn {
namespace {

TEST(DropoutTest, ZeroesAboutPAndScalesSurvivors) {
  Dropout drop(0.25f, /*seed=*/7);
  Tensor y = drop(Variable(Tensor::Full(Shape{100, 100}, 1))).value();
  const float* p = y.data<float>();
  std::int64_t zeros = 0;
  for (std::int64_t i = 0; i < y.numel(); ++i) {
    if (p[i] == 0) {
      ++zeros;
    } else {
      EXPECT_FLOAT_EQ(p[i], 1 / 0.75f);
    }
  }
  // 10000 Bernoulli(0.25) draws: standard deviation ~43.
  EXPECT_NEAR(static_cast<double>(zeros), 2500, 200);
  EXPECT_NEAR(MeanAll(y), 1, 0.05f);
}

TEST(DropoutTest, IdentityInEvalMode) {
  Dropout drop(0.5f);
  drop.Eval();
  Tensor x = Tensor::Full(Shape{8}, 3);
  EXPECT_TRUE(AllClose(drop(Variable(x)).value(), x, 0, 0));
}

TEST(DropoutTest, GradientFollowsTheMask) {
  Dropout drop(0.5f, 3);
  Variable x(Tensor::Full(Shape{64}, 1), /*requires_grad=*/true);
  Variable y = drop(x);
  autograd::SumAll(y).Backward();
  EXPECT_TRUE(AllClose(x.grad(), y.value(), 0, 0));
}

TEST(DropoutTest, SameSeedSameMask) {
  Dropout a(0.5f, 11);
  Dropout b(0.5f, 11);
  Variable x(Tensor::Full(Shape{32}, 1));
  EXPECT_TRUE(AllClose(a(x).value(), b(x).value(), 0, 0));
  // Successive calls draw fresh masks.
  EXPECT_FALSE(AllClose(a(x).value(), a(x).value(), 0, 0));
}

TEST(DropoutDeathTest, ProbabilityOutOfRange) { EXPECT_DEATH(Dropout(1.0f), "\\[0, 1\\)"); }

}  // namespace
}  // namespace rml::nn

#include "rml/losses/regression.h"

#include <span>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/grad_check.h"
#include "rml/autograd/variable.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/losses/reduction.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::losses {
namespace {

Variable Prediction() { return Variable(Tensor::FromValues(Shape{4}, {1, -2, 0.5f, 3})); }
Tensor Target() { return Tensor::Zeros(Shape{4}); }

float Value(const Variable& v) { return v.value().data<float>()[0]; }

TEST(RegressionLossTest, MseAveragesSquares) {
  EXPECT_FLOAT_EQ(Value(MseLoss(Prediction(), Target())), (1 + 4 + 0.25f + 9) / 4);
  EXPECT_FLOAT_EQ(Value(MseLoss(Prediction(), Target(), Reduction::kSum)), 1 + 4 + 0.25f + 9);
}

TEST(RegressionLossTest, MaeAveragesAbsoluteValues) {
  EXPECT_FLOAT_EQ(Value(MaeLoss(Prediction(), Target())), (1 + 2 + 0.5f + 3) / 4);
}

TEST(RegressionLossTest, HuberIsQuadraticInsideDeltaAndLinearOutside) {
  Tensor per = HuberLoss(Prediction(), Target(), 1, Reduction::kNone).value();
  const std::vector<float> expected = {0.5f, 1.5f, 0.125f, 2.5f};
  for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(per.data<float>()[i], expected[i]) << i;
}

TEST(RegressionLossTest, HuberWithLargeDeltaIsHalfMse) {
  EXPECT_FLOAT_EQ(Value(HuberLoss(Prediction(), Target(), 10)),
                  0.5f * Value(MseLoss(Prediction(), Target())));
}

TEST(RegressionLossTest, Gradients) {
  random::Generator gen(1);
  const Tensor target = random::Normal(Shape{3, 4}, gen);
  const std::vector<Tensor> inputs = {random::Normal(Shape{3, 4}, gen)};
  for (Reduction reduction : {Reduction::kMean, Reduction::kSum, Reduction::kNone}) {
    for (auto loss :
         {+[](const Variable& p, const Tensor& t, Reduction r) { return MseLoss(p, t, r); },
          +[](const Variable& p, const Tensor& t, Reduction r) { return MaeLoss(p, t, r); },
          +[](const Variable& p, const Tensor& t, Reduction r) {
            return HuberLoss(p, t, 0.7f, r);
          }}) {
      Status status = autograd::GradCheck(
          [&](std::span<const Variable> in) { return loss(in[0], target, reduction); }, inputs);
      EXPECT_TRUE(status.ok()) << status.message();
    }
  }
}

TEST(RegressionLossDeathTest, ShapesMustMatch) {
  EXPECT_DEATH(MseLoss(Prediction(), Tensor::Zeros(Shape{3})), "differ in shape");
}

}  // namespace
}  // namespace rml::losses

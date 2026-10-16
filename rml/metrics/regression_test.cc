#include "rml/metrics/regression.h"

#include <cmath>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::metrics {
namespace {

// The scikit-learn docs examples: mse 0.375, mae 0.5, r2 0.9486,
// explained variance 0.9572, median absolute error 0.5.
const Tensor kTrue = Tensor::FromValues(Shape{4}, {3, -0.5f, 2, 7});
const Tensor kPred = Tensor::FromValues(Shape{4}, {2.5f, 0, 2, 8});

TEST(RegressionMetricsTest, MatchesScikitLearnExamples) {
  EXPECT_FLOAT_EQ(MeanSquaredError(kTrue, kPred), 0.375f);
  EXPECT_FLOAT_EQ(RootMeanSquaredError(kTrue, kPred), std::sqrt(0.375f));
  EXPECT_FLOAT_EQ(MeanAbsoluteError(kTrue, kPred), 0.5f);
  EXPECT_FLOAT_EQ(MedianAbsoluteError(kTrue, kPred), 0.5f);
  EXPECT_NEAR(R2Score(kTrue, kPred), 0.948608, 1e-6);
  EXPECT_NEAR(ExplainedVariance(kTrue, kPred), 0.957173, 1e-6);
  // (0.5/3 + 0.5/0.5 + 0 + 1/7) / 4
  EXPECT_NEAR(MeanAbsolutePercentageError(kTrue, kPred), (0.5 / 3 + 1 + 1.0 / 7) / 4, 1e-6);
}

TEST(RegressionMetricsTest, R2Baselines) {
  EXPECT_FLOAT_EQ(R2Score(kTrue, kTrue), 1.0f);
  EXPECT_NEAR(R2Score(kTrue, Tensor::Full(Shape{4}, 2.875f)), 0.0f, 1e-6);
  EXPECT_LT(R2Score(kTrue, Tensor::Full(Shape{4}, 100)), 0.0f);
  const Tensor constant = Tensor::Full(Shape{3}, 2);
  EXPECT_EQ(R2Score(constant, constant), 1.0f);
  EXPECT_EQ(R2Score(constant, Tensor::Full(Shape{3}, 1)), 0.0f);
}

TEST(RegressionMetricsTest, ExplainedVarianceIgnoresBias) {
  EXPECT_FLOAT_EQ(ExplainedVariance(kTrue, Tensor::FromValues(Shape{4}, {4, 0.5f, 3, 8})), 1.0f);
}

TEST(RegressionMetricsTest, AcceptsMatricesAndRejectsMismatch) {
  const Tensor a = Tensor::FromValues(Shape{2, 2}, {1, 2, 3, 4});
  EXPECT_FLOAT_EQ(MeanSquaredError(a, Tensor::Zeros(Shape{2, 2})), 7.5f);
  EXPECT_DEATH(MeanSquaredError(a, Tensor::Zeros(Shape{4})), "differ in shape");
}

}  // namespace
}  // namespace rml::metrics

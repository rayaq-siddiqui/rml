#include "rml/classical/naive_bayes.h"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::classical {
namespace {

Tensor Labels(const std::vector<std::int32_t>& v) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(v.size())}, v);
}

double NormalLogPdf(double x, double mean, double var) {
  return -0.5 * std::log(2 * std::numbers::pi * var) - (x - mean) * (x - mean) / (2 * var);
}

TEST(GaussianNbTest, MatchesHandComputedPosterior) {
  // Class 0 at x = 0, 2 (mean 1, var 1); class 1 at x = 4, 6, 8 (mean 6, var 8/3).
  const Tensor x = Tensor::FromValues(Shape{5, 1}, {0, 2, 4, 6, 8});
  GaussianNb::Options options;
  options.var_smoothing = 0;
  GaussianNb model(options);
  ASSERT_TRUE(model.Fit(x, Labels({0, 0, 1, 1, 1})).ok());
  EXPECT_NEAR(model.class_prior().data<float>()[0], 0.4, 1e-7);
  EXPECT_NEAR(model.means().data<float>()[1], 6, 1e-6);
  EXPECT_NEAR(model.variances().data<float>()[1], 8.0 / 3, 1e-6);

  const double q = 3;
  const double j0 = std::log(0.4) + NormalLogPdf(q, 1, 1);
  const double j1 = std::log(0.6) + NormalLogPdf(q, 6, 8.0 / 3);
  const double p1 = 1 / (1 + std::exp(j0 - j1));
  const Tensor probs = model.PredictProba(Tensor::FromValues(Shape{1, 1}, {3}));
  EXPECT_NEAR(probs.data<float>()[1], p1, 1e-6);
  EXPECT_NEAR(probs.data<float>()[0] + probs.data<float>()[1], 1, 1e-6);
}

TEST(GaussianNbTest, SmoothingHandlesConstantFeatures) {
  // Feature 1 is constant within each class; without smoothing its variance
  // would be zero.
  const Tensor x = Tensor::FromValues(Shape{4, 2}, {0, 1, 1, 1, 5, 3, 6, 3});
  GaussianNb model;
  ASSERT_TRUE(model.Fit(x, Labels({0, 0, 1, 1})).ok());
  const Tensor pred = model.Predict(Tensor::FromValues(Shape{2, 2}, {0.5f, 1, 5.5f, 3}));
  EXPECT_EQ(pred.data<std::int32_t>()[0], 0);
  EXPECT_EQ(pred.data<std::int32_t>()[1], 1);
  const Tensor log_probs = model.PredictLogProba(Tensor::FromValues(Shape{1, 2}, {0.5f, 2}));
  EXPECT_TRUE(std::isfinite(log_probs.data<float>()[0]));
}

TEST(GaussianNbTest, MissingClassIsAnError) {
  const Tensor x = Tensor::FromValues(Shape{2, 1}, {0, 1});
  GaussianNb model;
  EXPECT_EQ(model.Fit(x, Labels({0, 2})).code(), StatusCode::kInvalidArgument);
}

TEST(MultinomialNbTest, LaplaceSmoothedEstimates) {
  // Two "documents" per class over a 3-word vocabulary.
  const Tensor x = Tensor::FromValues(Shape{4, 3}, {2, 1, 0, 3, 0, 0, 0, 1, 2, 0, 0, 3});
  MultinomialNb model;
  ASSERT_TRUE(model.Fit(x, Labels({0, 0, 1, 1})).ok());
  // Class 0 counts (5, 1, 0) + 1 over total 9; class 1 counts (0, 1, 5) + 1.
  const float* lp = model.feature_log_prob().data<float>();
  EXPECT_NEAR(lp[0], std::log(6.0 / 9), 1e-6);
  EXPECT_NEAR(lp[2], std::log(1.0 / 9), 1e-6);
  EXPECT_NEAR(lp[5], std::log(6.0 / 9), 1e-6);
  EXPECT_NEAR(model.class_log_prior().data<float>()[0], std::log(0.5), 1e-7);

  // Document (1, 0, 1): both classes give 6/9 * 1/9, so the posterior is even.
  const Tensor probs = model.PredictProba(Tensor::FromValues(Shape{1, 3}, {1, 0, 1}));
  EXPECT_NEAR(probs.data<float>()[0], 0.5, 1e-6);
  const Tensor pred = model.Predict(Tensor::FromValues(Shape{2, 3}, {4, 0, 0, 0, 0, 4}));
  EXPECT_EQ(pred.data<std::int32_t>()[0], 0);
  EXPECT_EQ(pred.data<std::int32_t>()[1], 1);
}

TEST(MultinomialNbTest, NegativeCountsAreAnError) {
  MultinomialNb model;
  EXPECT_EQ(model.Fit(Tensor::FromValues(Shape{2, 1}, {-1, 1}), Labels({0, 1})).code(),
            StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::classical

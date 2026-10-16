#include "rml/classical/linear_regression.h"

#include <cstdint>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matmul.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::classical {
namespace {

// y = x . [2, -1, 0.5] + 3 + noise.
struct Data {
  Tensor x;
  Tensor y;
};
Data MakeData(std::int64_t n, float noise, std::uint64_t seed) {
  random::Generator gen(seed);
  Data data;
  data.x = random::Normal(Shape{n, 3}, gen);
  const Tensor w = Tensor::FromValues(Shape{3, 1}, {2, -1, 0.5f});
  data.y = Add(Add(linalg::MatMul(data.x, w).Reshape(Shape{n}), 3.0f),
               random::Normal(Shape{n}, gen, 0, noise));
  return data;
}

TEST(LinearRegressionTest, RecoversExactLinearMap) {
  const Data data = MakeData(50, 0, 1);
  LinearRegression model;
  ASSERT_TRUE(model.Fit(data.x, data.y).ok());
  EXPECT_TRUE(AllClose(model.coef(), Tensor::FromValues(Shape{3}, {2, -1, 0.5f}), 0, 1e-5f));
  EXPECT_NEAR(model.intercept(), 3, 1e-5);
  EXPECT_TRUE(AllClose(model.Predict(data.x), data.y, 0, 1e-4f));
}

TEST(LinearRegressionTest, WithoutInterceptFitsThroughOrigin) {
  const Tensor x = Tensor::FromValues(Shape{3, 1}, {1, 2, 3});
  const Tensor y = Tensor::FromValues(Shape{3}, {2, 4, 7});
  LinearRegression::Options options;
  options.fit_intercept = false;
  LinearRegression model(options);
  ASSERT_TRUE(model.Fit(x, y).ok());
  // w = x.y / x.x = 31 / 14
  EXPECT_NEAR(model.coef().At<float>({0}), 31.0 / 14, 1e-6);
  EXPECT_EQ(model.intercept(), 0);
}

TEST(LinearRegressionTest, RidgeShrinksTowardZero) {
  // One feature, centered: w = x.y / (x.x + l2).
  const Tensor x = Tensor::FromValues(Shape{4, 1}, {-3, -1, 1, 3});
  const Tensor y = Tensor::FromValues(Shape{4}, {-5, -1, 3, 7});
  LinearRegression::Options options;
  options.l2 = 10;
  LinearRegression model(options);
  ASSERT_TRUE(model.Fit(x, y).ok());
  EXPECT_NEAR(model.coef().At<float>({0}), 40.0 / 30, 1e-6);
  EXPECT_NEAR(model.intercept(), 1, 1e-6);
}

TEST(LinearRegressionTest, CollinearFeaturesNeedRidge) {
  const Tensor x = Tensor::FromValues(Shape{4, 2}, {1, 2, 2, 4, 3, 6, 4, 8});
  const Tensor y = Tensor::FromValues(Shape{4}, {1, 2, 3, 4});
  LinearRegression ols;
  EXPECT_EQ(ols.Fit(x, y).code(), StatusCode::kInvalidArgument);
  LinearRegression::Options options;
  options.l2 = 1e-3;
  LinearRegression ridge(options);
  ASSERT_TRUE(ridge.Fit(x, y).ok());
  // The weight splits as w1 + 2 w2 ~ 1 along the minimum-norm direction (1, 2) / 5.
  EXPECT_NEAR(ridge.coef().At<float>({0}), 0.2, 1e-3);
  EXPECT_NEAR(ridge.coef().At<float>({1}), 0.4, 1e-3);
}

TEST(LinearRegressionTest, GradientDescentMatchesNormalEquations) {
  const Data data = MakeData(200, 0.3f, 2);
  for (double l2 : {0.0, 5.0}) {
    LinearRegression::Options options;
    options.l2 = l2;
    LinearRegression exact(options);
    ASSERT_TRUE(exact.Fit(data.x, data.y).ok());
    options.solver = LinearRegression::Solver::kGradientDescent;
    LinearRegression gd(options);
    ASSERT_TRUE(gd.Fit(data.x, data.y).ok());
    EXPECT_GT(gd.iterations(), 1);
    EXPECT_LT(gd.iterations(), options.max_iterations);
    EXPECT_TRUE(AllClose(gd.coef(), exact.coef(), 0, 1e-5f)) << l2;
    EXPECT_NEAR(gd.intercept(), exact.intercept(), 1e-5) << l2;
  }
}

TEST(LinearRegressionTest, GradientDescentReportsDivergence) {
  const Data data = MakeData(50, 0.1f, 3);
  LinearRegression::Options options;
  options.solver = LinearRegression::Solver::kGradientDescent;
  options.learning_rate = 10;
  LinearRegression model(options);
  EXPECT_EQ(model.Fit(data.x, data.y).code(), StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::classical

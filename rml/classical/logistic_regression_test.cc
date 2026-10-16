#include "rml/classical/logistic_regression.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::classical {
namespace {

struct Blobs {
  Tensor x;
  Tensor y;
};

// Gaussian blobs around `centers` (k x 2), `per_class` points each.
Blobs MakeBlobs(const std::vector<float>& centers, std::int64_t per_class, float spread,
                std::uint64_t seed) {
  const auto k = static_cast<std::int64_t>(centers.size() / 2);
  random::Generator gen(seed);
  Blobs b;
  b.x = Tensor::Empty(Shape{k * per_class, 2});
  b.y = Tensor::Empty(Shape{k * per_class}, DType::kI32);
  for (std::int64_t c = 0; c < k; ++c) {
    for (std::int64_t i = 0; i < per_class; ++i) {
      const std::int64_t r = c * per_class + i;
      b.x.data<float>()[2 * r] =
          centers[static_cast<std::size_t>(2 * c)] + spread * gen.NextNormal();
      b.x.data<float>()[2 * r + 1] =
          centers[static_cast<std::size_t>(2 * c + 1)] + spread * gen.NextNormal();
      b.y.data<std::int32_t>()[r] = static_cast<std::int32_t>(c);
    }
  }
  return b;
}

Tensor Labels(const std::vector<std::int32_t>& v) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(v.size())}, v);
}

double Accuracy(const Tensor& pred, const Tensor& y) {
  std::int64_t hits = 0;
  for (std::int64_t i = 0; i < y.dim(0); ++i) {
    hits += pred.data<std::int32_t>()[i] == y.data<std::int32_t>()[i];
  }
  return static_cast<double>(hits) / static_cast<double>(y.dim(0));
}

// The objective's gradient computed directly from predicted probabilities:
// X^T (P - Y) + W / C for the weights and sum(P - Y) for the intercepts.
double LargestGradient(const LogisticRegression& model, const Tensor& x, const Tensor& y,
                       double c) {
  const Tensor probs = model.PredictProba(x);
  const std::int64_t n = x.dim(0);
  const std::int64_t d = x.dim(1);
  const std::int64_t outputs = model.coef().dim(0);
  double largest = 0;
  for (std::int64_t o = 0; o < outputs; ++o) {
    const std::int64_t k = outputs == 1 ? 1 : o;
    for (std::int64_t j = 0; j <= d; ++j) {
      double g = j < d ? model.coef().data<float>()[o * d + j] / c : 0;
      for (std::int64_t i = 0; i < n; ++i) {
        const double r = probs.data<float>()[i * model.num_classes() + k] -
                         (y.data<std::int32_t>()[i] == k ? 1.0 : 0.0);
        g += r * (j < d ? x.data<float>()[i * d + j] : 1.0);
      }
      largest = std::max(largest, std::abs(g));
    }
  }
  return largest;
}

TEST(LogisticRegressionTest, SymmetricOneFeatureHasClosedForm) {
  // Points -1 (class 0) and 1 (class 1): by symmetry b = 0, and the gradient
  // condition reduces to w = 2 sigmoid(-w).
  const Tensor x = Tensor::FromValues(Shape{2, 1}, {-1, 1});
  const Tensor y = Labels({0, 1});
  LogisticRegression model;
  ASSERT_TRUE(model.Fit(x, y).ok());
  const double w = model.coef().data<float>()[0];
  EXPECT_NEAR(w, 2 / (1 + std::exp(w)), 1e-6);
  EXPECT_NEAR(w, 0.6748, 1e-3);
  EXPECT_NEAR(model.intercept().data<float>()[0], 0, 1e-6);
}

TEST(LogisticRegressionTest, BinaryFitIsStationary) {
  const Blobs b = MakeBlobs({-1, 0, 1, 0.5f}, 60, 1.0f, 1);
  for (double c : {0.1, 1.0, 100.0}) {
    LogisticRegression::Options options;
    options.c = c;
    LogisticRegression model(options);
    ASSERT_TRUE(model.Fit(b.x, b.y).ok());
    EXPECT_EQ(model.coef().shape(), (Shape{1, 2}));
    EXPECT_LT(model.iterations(), 20);
    // f32 weights round the double optimum, so the gradient is small, not 0.
    EXPECT_LT(LargestGradient(model, b.x, b.y, c), 1e-3) << c;
  }
}

TEST(LogisticRegressionTest, StrongerPenaltyShrinksWeights) {
  const Blobs b = MakeBlobs({-1, 0, 1, 0.5f}, 60, 1.0f, 2);
  LogisticRegression::Options weak;
  weak.c = 100;
  LogisticRegression::Options strong;
  strong.c = 0.01;
  LogisticRegression a(weak);
  LogisticRegression s(strong);
  ASSERT_TRUE(a.Fit(b.x, b.y).ok());
  ASSERT_TRUE(s.Fit(b.x, b.y).ok());
  EXPECT_LT(std::abs(s.coef().data<float>()[0]), std::abs(a.coef().data<float>()[0]));
}

TEST(LogisticRegressionTest, MultinomialSeparatesBlobs) {
  const Blobs b = MakeBlobs({0, 3, -3, -2, 3, -2}, 50, 0.7f, 3);
  LogisticRegression model;
  ASSERT_TRUE(model.Fit(b.x, b.y).ok());
  EXPECT_EQ(model.num_classes(), 3);
  EXPECT_EQ(model.coef().shape(), (Shape{3, 2}));
  EXPECT_LT(LargestGradient(model, b.x, b.y, 1.0), 1e-3);
  EXPECT_GT(Accuracy(model.Predict(b.x), b.y), 0.97);

  const Tensor probs = model.PredictProba(b.x);
  for (std::int64_t i = 0; i < probs.dim(0); ++i) {
    const float* row = probs.data<float>() + i * 3;
    EXPECT_NEAR(row[0] + row[1] + row[2], 1, 1e-6);
  }
  // The softmax intercepts are only fixed up to a constant; the Hessian
  // damping picks the minimum-norm one, which sums to zero.
  const float* b0 = model.intercept().data<float>();
  EXPECT_NEAR(b0[0] + b0[1] + b0[2], 0, 1e-3);
}

TEST(LogisticRegressionTest, SeparableDataStaysFinite) {
  const Tensor x = Tensor::FromValues(Shape{4, 1}, {-2, -1, 1, 2});
  const Tensor y = Labels({0, 0, 1, 1});
  LogisticRegression::Options options;
  options.c = 1e4;
  LogisticRegression model(options);
  ASSERT_TRUE(model.Fit(x, y).ok());
  EXPECT_TRUE(std::isfinite(model.coef().data<float>()[0]));
  EXPECT_EQ(Accuracy(model.Predict(x), y), 1);
}

TEST(LogisticRegressionTest, OneClassIsAnError) {
  const Tensor x = Tensor::FromValues(Shape{2, 1}, {0, 1});
  const Tensor y = Labels({0, 0});
  LogisticRegression model;
  EXPECT_EQ(model.Fit(x, y).code(), StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::classical

#include "rml/classical/svm.h"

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

using Kernel = SupportVectorClassifier::Kernel;

struct Data {
  Tensor x;
  Tensor y;
};

// Two Gaussian blobs at (-gap, 0) and (gap, 0), labels 0 and 1 alternating.
Data MakeBlobs(std::int64_t n, float gap, float spread, std::uint64_t seed) {
  random::Generator gen(seed);
  Data d{Tensor::Empty(Shape{n, 2}), Tensor::Empty(Shape{n}, DType::kI32)};
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int32_t label = static_cast<std::int32_t>(i % 2);
    d.x.data<float>()[2 * i] = (label == 1 ? gap : -gap) + spread * gen.NextNormal();
    d.x.data<float>()[2 * i + 1] = spread * gen.NextNormal();
    d.y.data<std::int32_t>()[i] = label;
  }
  return d;
}

// Uniform points in [-1, 1]^2, labelled 1 when x0 * x1 > 0: not linearly
// separable.
Data MakeXor(std::int64_t n, std::uint64_t seed) {
  random::Generator gen(seed);
  Data d{Tensor::Empty(Shape{n, 2}), Tensor::Empty(Shape{n}, DType::kI32)};
  for (std::int64_t i = 0; i < n; ++i) {
    const float a = 2 * gen.NextFloat() - 1, b = 2 * gen.NextFloat() - 1;
    d.x.data<float>()[2 * i] = a;
    d.x.data<float>()[2 * i + 1] = b;
    d.y.data<std::int32_t>()[i] = a * b > 0 ? 1 : 0;
  }
  return d;
}

double Accuracy(const Tensor& predicted, const Tensor& y) {
  std::int64_t hits = 0;
  for (std::int64_t i = 0; i < y.dim(0); ++i) {
    hits += predicted.data<std::int32_t>()[i] == y.data<std::int32_t>()[i];
  }
  return static_cast<double>(hits) / static_cast<double>(y.dim(0));
}

// The KKT conditions of the dual, which the solver stops on: y f(x) >= 1
// where alpha = 0, = 1 where 0 < alpha < C, <= 1 where alpha = C; and
// sum alpha y = 0.
void ExpectOptimal(const SupportVectorClassifier& svm, const Data& d, double c, double tol) {
  const Tensor scores = svm.DecisionFunction(d.x);
  std::vector<double> alpha(static_cast<std::size_t>(d.y.dim(0)), 0.0);
  double balance = 0;
  for (std::size_t s = 0; s < svm.support().size(); ++s) {
    const double coef = svm.dual_coef().data<float>()[s];
    alpha[static_cast<std::size_t>(svm.support()[s])] = std::abs(coef);
    balance += coef;
  }
  EXPECT_NEAR(balance, 0, 1e-4 * c);
  for (std::int64_t i = 0; i < d.y.dim(0); ++i) {
    const double margin = (d.y.data<std::int32_t>()[i] == 1 ? 1 : -1) * scores.data<float>()[i];
    const double a = alpha[static_cast<std::size_t>(i)];
    if (a == 0) {
      EXPECT_GT(margin, 1 - tol) << "point " << i;
    } else if (a < c * (1 - 1e-6)) {
      EXPECT_NEAR(margin, 1, tol) << "point " << i;
    } else {
      EXPECT_LT(margin, 1 + tol) << "point " << i;
    }
  }
}

TEST(SupportVectorClassifierTest, SeparableBlobsGetAMaximumMarginLine) {
  const Data d = MakeBlobs(60, 2.0f, 0.5f, 1);
  SupportVectorClassifier svm({.kernel = Kernel::kLinear, .c = 1000, .tolerance = 1e-6});
  ASSERT_TRUE(svm.Fit(d.x, d.y).ok());
  EXPECT_EQ(Accuracy(svm.Predict(d.x), d.y), 1.0);
  ExpectOptimal(svm, d, 1000, 1e-4);
  // A maximum-margin line in 2-D is pinned by a few points.
  EXPECT_GE(svm.support().size(), 2u);
  EXPECT_LE(svm.support().size(), 4u);
  // The support vectors lie exactly on the margin.
  const Tensor on_margin = svm.DecisionFunction(svm.support_vectors());
  for (std::int64_t s = 0; s < on_margin.dim(0); ++s) {
    EXPECT_NEAR(std::abs(on_margin.data<float>()[s]), 1, 1e-4);
  }
}

TEST(SupportVectorClassifierTest, SmallerCAllowsAWiderSofterMargin) {
  const Data d = MakeBlobs(200, 1.0f, 0.7f, 2);
  std::size_t previous = 0;
  for (const double c : {100.0, 1.0, 0.01}) {
    SCOPED_TRACE(c);
    SupportVectorClassifier svm({.kernel = Kernel::kLinear, .c = c, .tolerance = 1e-5});
    ASSERT_TRUE(svm.Fit(d.x, d.y).ok());
    ExpectOptimal(svm, d, c, 1e-3);
    EXPECT_GT(svm.support().size(), previous);
    previous = svm.support().size();
  }
}

TEST(SupportVectorClassifierTest, RbfKernelSeparatesXor) {
  const Data train = MakeXor(300, 3);
  const Data test = MakeXor(300, 4);
  SupportVectorClassifier rbf({.kernel = Kernel::kRbf, .c = 10, .gamma = 2});
  ASSERT_TRUE(rbf.Fit(train.x, train.y).ok());
  ExpectOptimal(rbf, train, 10, 2e-3);
  EXPECT_GT(Accuracy(rbf.Predict(test.x), test.y), 0.93);

  SupportVectorClassifier linear({.kernel = Kernel::kLinear, .c = 10});
  ASSERT_TRUE(linear.Fit(train.x, train.y).ok());
  EXPECT_LT(Accuracy(linear.Predict(test.x), test.y), 0.7);
}

TEST(SupportVectorClassifierTest, PolynomialKernelOfDegreeTwoSeparatesXor) {
  // (x . z)^2 includes the feature x0 x1, which is the XOR label's sign.
  const Data train = MakeXor(200, 5);
  SupportVectorClassifier svm(
      {.kernel = Kernel::kPolynomial, .c = 100, .gamma = 1, .degree = 2, .coef0 = 0});
  ASSERT_TRUE(svm.Fit(train.x, train.y).ok());
  EXPECT_GT(Accuracy(svm.Predict(train.x), train.y), 0.97);
  ExpectOptimal(svm, train, 100, 2e-3);
}

TEST(SupportVectorClassifierTest, ScaledGammaUsesTheFeatureVariance) {
  // Entries {0, 2, 0, 2} have variance 1, so gamma = 1 / (2 * 1).
  const Tensor x = Tensor::FromValues<float>(Shape{2, 2}, std::vector<float>{0, 2, 2, 0});
  const Tensor y = Tensor::FromValues<std::int32_t>(Shape{2}, std::vector<std::int32_t>{0, 1});
  SupportVectorClassifier svm;
  ASSERT_TRUE(svm.Fit(x, y).ok());
  EXPECT_DOUBLE_EQ(svm.gamma(), 0.5);
}

TEST(SupportVectorClassifierTest, RejectsBadLabels) {
  const Tensor x = Tensor::FromValues<float>(Shape{3, 1}, std::vector<float>{0, 1, 2});
  EXPECT_FALSE(
      SupportVectorClassifier()
          .Fit(x, Tensor::FromValues<std::int32_t>(Shape{3}, std::vector<std::int32_t>{1, 1, 1}))
          .ok());
  EXPECT_FALSE(
      SupportVectorClassifier()
          .Fit(x, Tensor::FromValues<std::int32_t>(Shape{3}, std::vector<std::int32_t>{0, 1, 2}))
          .ok());
}

TEST(SupportVectorClassifierTest, ReportsNonConvergence) {
  const Data d = MakeXor(100, 6);
  SupportVectorClassifier svm({.c = 10, .max_iterations = 3});
  EXPECT_FALSE(svm.Fit(d.x, d.y).ok());
}

}  // namespace
}  // namespace rml::classical

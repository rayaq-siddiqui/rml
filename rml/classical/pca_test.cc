#include "rml/classical/pca.h"

#include <cmath>
#include <cstdint>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::classical {
namespace {

// Points spread with stddev 3 along (1, 1) / sqrt 2 and 0.5 across it, plus
// a third feature of small noise, around the mean (1, 2, 3).
Tensor Elongated(std::int64_t n, std::uint64_t seed) {
  random::Generator gen(seed);
  Tensor x = Tensor::Empty(Shape{n, 3});
  const float r = 1 / std::sqrt(2.0f);
  for (std::int64_t i = 0; i < n; ++i) {
    const float a = 3 * gen.NextNormal();
    const float b = 0.5f * gen.NextNormal();
    x.data<float>()[3 * i] = 1 + r * (a - b);
    x.data<float>()[3 * i + 1] = 2 + r * (a + b);
    x.data<float>()[3 * i + 2] = 3 + 0.1f * gen.NextNormal();
  }
  return x;
}

// Sample covariance of columns a and b of z.
double Covariance(const Tensor& z, std::int64_t a, std::int64_t b) {
  const std::int64_t n = z.dim(0);
  const std::int64_t w = z.dim(1);
  double ma = 0;
  double mb = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    ma += z.data<float>()[i * w + a];
    mb += z.data<float>()[i * w + b];
  }
  ma /= static_cast<double>(n);
  mb /= static_cast<double>(n);
  double s = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    s += (z.data<float>()[i * w + a] - ma) * (z.data<float>()[i * w + b] - mb);
  }
  return s / static_cast<double>(n - 1);
}

TEST(PcaTest, FindsTheLongAxis) {
  const Tensor x = Elongated(2000, 1);
  Pca pca;
  ASSERT_TRUE(pca.Fit(x).ok());
  EXPECT_EQ(pca.components().shape(), (Shape{3, 3}));
  const float* v = pca.components().data<float>();
  const double r = 1 / std::sqrt(2.0);
  EXPECT_NEAR(v[0], r, 0.02);
  EXPECT_NEAR(v[1], r, 0.02);
  EXPECT_NEAR(v[2], 0, 0.02);
  EXPECT_NEAR(pca.explained_variance().data<float>()[0], 9, 0.6);
  EXPECT_NEAR(pca.explained_variance().data<float>()[1], 0.25, 0.03);
  EXPECT_NEAR(pca.mean().data<float>()[2], 3, 0.02);
  double ratio = 0;
  for (int k = 0; k < 3; ++k) ratio += pca.explained_variance_ratio().data<float>()[k];
  EXPECT_NEAR(ratio, 1, 1e-6);
  // Each axis has its largest entry positive.
  for (int k = 0; k < 3; ++k) {
    float largest = 0;
    for (int j = 0; j < 3; ++j) {
      if (std::abs(v[3 * k + j]) > std::abs(largest)) largest = v[3 * k + j];
    }
    EXPECT_GT(largest, 0);
  }
}

TEST(PcaTest, ProjectionsAreUncorrelatedWithComponentVariance) {
  const Tensor x = Elongated(500, 2);
  Pca pca;
  ASSERT_TRUE(pca.Fit(x).ok());
  const Tensor z = pca.Transform(x);
  for (std::int64_t a = 0; a < 3; ++a) {
    EXPECT_NEAR(Covariance(z, a, a), pca.explained_variance().data<float>()[a], 1e-3);
    for (std::int64_t b = a + 1; b < 3; ++b) EXPECT_NEAR(Covariance(z, a, b), 0, 1e-3);
  }
}

TEST(PcaTest, FullInverseTransformRoundTrips) {
  const Tensor x = Elongated(100, 3);
  for (bool whiten : {false, true}) {
    Pca::Options options;
    options.whiten = whiten;
    Pca pca(options);
    ASSERT_TRUE(pca.Fit(x).ok());
    EXPECT_TRUE(AllClose(pca.InverseTransform(pca.Transform(x)), x, 0, 1e-4f)) << whiten;
  }
}

TEST(PcaTest, WhitenedProjectionsHaveUnitVariance) {
  const Tensor x = Elongated(500, 4);
  Pca::Options options;
  options.num_components = 2;
  options.whiten = true;
  Pca pca(options);
  ASSERT_TRUE(pca.Fit(x).ok());
  const Tensor z = pca.Transform(x);
  EXPECT_EQ(z.shape(), (Shape{500, 2}));
  EXPECT_NEAR(Covariance(z, 0, 0), 1, 1e-4);
  EXPECT_NEAR(Covariance(z, 1, 1), 1, 1e-4);
}

TEST(PcaTest, TruncatedReconstructionDropsMinorVariance) {
  const Tensor x = Elongated(500, 5);
  Pca::Options options;
  options.num_components = 1;
  Pca pca(options);
  ASSERT_TRUE(pca.Fit(x).ok());
  const Tensor back = pca.InverseTransform(pca.Transform(x));
  // Mean squared reconstruction error equals the discarded variance
  // (times (n - 1) / n), here about 0.25 + 0.01.
  double error = 0;
  for (std::int64_t i = 0; i < x.numel(); ++i) {
    const double diff = back.data<float>()[i] - x.data<float>()[i];
    error += diff * diff;
  }
  EXPECT_NEAR(error / 500, 0.26, 0.04);
}

TEST(PcaTest, RejectsBadComponentCounts) {
  const Tensor x = Elongated(10, 6);
  Pca::Options options;
  options.num_components = 4;
  Pca pca(options);
  EXPECT_EQ(pca.Fit(x).code(), StatusCode::kInvalidArgument);
  Pca single;
  EXPECT_EQ(single.Fit(Tensor::FromValues(Shape{1, 2}, {1, 2})).code(),
            StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::classical

#include "rml/linalg/eigen.h"

#include <cmath>
#include <cstdint>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matmul.h"
#include "rml/linalg/matrix.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::linalg {
namespace {

Tensor RandomSymmetric(std::int64_t n, std::uint64_t seed) {
  random::Generator gen(seed);
  const Tensor x = random::Normal(Shape{n, n}, gen);
  return Mul(Add(x, x.Transpose(0, 1)), 0.5f);
}

class EigenSizeTest : public ::testing::TestWithParam<std::int64_t> {};

TEST_P(EigenSizeTest, ReconstructsTheMatrix) {
  const std::int64_t n = GetParam();
  const Tensor a = RandomSymmetric(n, 1);
  const SymmetricEigen e = SymmetricEigenDecompose(a);
  const Tensor& v = e.eigenvectors;
  EXPECT_TRUE(AllClose(MatMul(v.Transpose(0, 1), v), Matrix::Identity(n).ToTensor(), 0, 1e-5f));
  // A V = V diag(w).
  EXPECT_TRUE(AllClose(MatMul(a, v), Mul(v, e.eigenvalues), 0, 1e-4f));
  for (std::int64_t i = 1; i < n; ++i) {
    EXPECT_LE(e.eigenvalues.At<float>({i - 1}), e.eigenvalues.At<float>({i}));
  }
  // The trace is the sum of the eigenvalues.
  float trace = 0;
  for (std::int64_t i = 0; i < n; ++i) trace += a.At<float>({i, i});
  EXPECT_NEAR(SumAll(e.eigenvalues), trace, 1e-4f * static_cast<float>(n));
}

INSTANTIATE_TEST_SUITE_P(Sizes, EigenSizeTest, ::testing::Values(1, 2, 7, 25));

TEST(EigenTest, KnownSpectrum) {
  const SymmetricEigen e = SymmetricEigenDecompose(Tensor::FromValues(Shape{2, 2}, {2, 1, 1, 2}));
  EXPECT_NEAR(e.eigenvalues.At<float>({0}), 1.0f, 1e-6f);
  EXPECT_NEAR(e.eigenvalues.At<float>({1}), 3.0f, 1e-6f);
  const float h = 1.0f / std::sqrt(2.0f);
  EXPECT_TRUE(AllClose(e.eigenvectors, Tensor::FromValues(Shape{2, 2}, {h, h, -h, h}), 0, 1e-6f));
}

TEST(EigenTest, DiagonalAndRepeatedEigenvalues) {
  const SymmetricEigen diagonal =
      SymmetricEigenDecompose(Tensor::FromValues(Shape{3, 3}, {5, 0, 0, 0, -1, 0, 0, 0, 2}));
  EXPECT_TRUE(AllClose(diagonal.eigenvalues, Tensor::FromValues(Shape{3}, {-1, 2, 5}), 0, 0));
  const SymmetricEigen identity = SymmetricEigenDecompose(Matrix::Identity(4).ToTensor());
  EXPECT_TRUE(AllClose(identity.eigenvalues, Tensor::Full(Shape{4}, 1), 0, 0));
}

TEST(EigenTest, ResolvesTinyEigenvaluesToRelativePrecision) {
  // A graded matrix: eigenvalues near 1 and near 1e-8.
  const Tensor a = Tensor::FromValues(Shape{2, 2}, {1, 1e-5f, 1e-5f, 1.1e-8f});
  const SymmetricEigen e = SymmetricEigenDecompose(a);
  // The exact smaller eigenvalue in double is about 1e-9.
  const double a00 = 1, a01 = 1e-5f, a11 = 1.1e-8f;
  const double mean = (a00 + a11) / 2;
  const double small = mean - std::hypot((a00 - a11) / 2, a01);
  EXPECT_NEAR(e.eigenvalues.At<float>({0}), small, 1e-6 * std::abs(small));
}

}  // namespace
}  // namespace rml::linalg

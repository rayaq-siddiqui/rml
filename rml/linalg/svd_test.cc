#include "rml/linalg/svd.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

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

Tensor RandomMatrix(std::int64_t rows, std::int64_t cols, std::uint64_t seed) {
  random::Generator gen(seed);
  return random::Normal(Shape{rows, cols}, gen);
}

void ExpectValidSvd(const Tensor& a, const Svd& svd) {
  const std::int64_t k = std::min(a.dim(0), a.dim(1));
  ASSERT_EQ(svd.u.shape(), (Shape{a.dim(0), k}));
  ASSERT_EQ(svd.s.shape(), (Shape{k}));
  ASSERT_EQ(svd.vt.shape(), (Shape{k, a.dim(1)}));
  const Tensor eye = Matrix::Identity(k).ToTensor();
  EXPECT_TRUE(AllClose(MatMul(svd.u.Transpose(0, 1), svd.u), eye, 0, 1e-5f));
  EXPECT_TRUE(AllClose(MatMul(svd.vt, svd.vt.Transpose(0, 1)), eye, 0, 1e-5f));
  EXPECT_TRUE(AllClose(MatMul(Mul(svd.u, svd.s), svd.vt), a, 1e-4f, 1e-4f));
  for (std::int64_t i = 0; i < k; ++i) {
    EXPECT_GE(svd.s.At<float>({i}), 0.0f);
    if (i > 0) {
      EXPECT_LE(svd.s.At<float>({i}), svd.s.At<float>({i - 1}));
    }
  }
}

class SvdShapeTest : public ::testing::TestWithParam<std::pair<std::int64_t, std::int64_t>> {};

TEST_P(SvdShapeTest, Reconstructs) {
  const auto [m, n] = GetParam();
  const Tensor a = RandomMatrix(m, n, 1);
  ExpectValidSvd(a, SvdDecompose(a));
}

INSTANTIATE_TEST_SUITE_P(Shapes, SvdShapeTest,
                         ::testing::Values(std::pair<std::int64_t, std::int64_t>{1, 1},
                                           std::pair<std::int64_t, std::int64_t>{1, 5},
                                           std::pair<std::int64_t, std::int64_t>{6, 6},
                                           std::pair<std::int64_t, std::int64_t>{12, 4},
                                           std::pair<std::int64_t, std::int64_t>{4, 12},
                                           std::pair<std::int64_t, std::int64_t>{30, 20}));

TEST(SvdTest, KnownSingularValues) {
  // [[3, 0], [4, 5]] has singular values 3 sqrt(5) and sqrt(5).
  const Tensor s = SingularValues(Tensor::FromValues(Shape{2, 2}, {3, 0, 4, 5}));
  EXPECT_NEAR(s.At<float>({0}), 3 * std::sqrt(5.0f), 1e-5f);
  EXPECT_NEAR(s.At<float>({1}), std::sqrt(5.0f), 1e-5f);
}

TEST(SvdTest, RankDeficientMatricesStillHaveOrthonormalFactors) {
  // Rank 1: an outer product.
  const Tensor rank_one = Tensor::FromValues(Shape{3, 3}, {1, 2, 3, 2, 4, 6, 3, 6, 9});
  const Svd svd = SvdDecompose(rank_one);
  ExpectValidSvd(rank_one, svd);
  EXPECT_NEAR(svd.s.At<float>({0}), 14.0f, 1e-5f);
  EXPECT_EQ(svd.s.At<float>({1}), 0.0f);
  EXPECT_EQ(svd.s.At<float>({2}), 0.0f);
  ExpectValidSvd(Tensor::Zeros(Shape{4, 2}), SvdDecompose(Tensor::Zeros(Shape{4, 2})));
}

TEST(SvdTest, SingularValuesAreSquareRootsOfGramEigenvalues) {
  const Tensor a = RandomMatrix(8, 5, 2);
  const Tensor s = SingularValues(a);
  const Tensor s_t = SingularValues(a.Transpose(0, 1));
  EXPECT_TRUE(AllClose(s, s_t, 1e-5f, 1e-5f));
  // The Frobenius norm squared is the sum of squared singular values.
  EXPECT_NEAR(SumAll(Square(a)), SumAll(Square(s)), 1e-3f);
}

}  // namespace
}  // namespace rml::linalg

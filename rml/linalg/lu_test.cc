#include "rml/linalg/lu.h"

#include <cmath>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matmul.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::linalg {
namespace {

Tensor RandomMatrix(std::int64_t rows, std::int64_t cols, std::uint64_t seed) {
  random::Generator gen(seed);
  return random::Normal(Shape{rows, cols}, gen);
}

class LuSizeTest : public ::testing::TestWithParam<std::int64_t> {};

TEST_P(LuSizeTest, PermutedAEqualsLTimesU) {
  const std::int64_t n = GetParam();
  const Tensor a = RandomMatrix(n, n, 1);
  const Lu lu = LuDecompose(a);
  ASSERT_EQ(lu.perm.size(), static_cast<std::size_t>(n));
  Tensor permuted = Tensor::Empty(Shape{n, n});
  for (std::int64_t i = 0; i < n; ++i) {
    permuted.Select(0, i).CopyFrom(a.Select(0, lu.perm[static_cast<std::size_t>(i)]));
  }
  EXPECT_TRUE(AllClose(MatMul(lu.l, lu.u), permuted, 1e-4f, 1e-4f));
  for (std::int64_t r = 0; r < n; ++r) {
    EXPECT_EQ(lu.l.At<float>({r, r}), 1.0f);
    for (std::int64_t c = r + 1; c < n; ++c) EXPECT_EQ(lu.l.At<float>({r, c}), 0.0f);
    for (std::int64_t c = 0; c < r; ++c) {
      EXPECT_EQ(lu.u.At<float>({r, c}), 0.0f);
      // Partial pivoting keeps every multiplier at most 1 in magnitude.
      EXPECT_LE(std::abs(lu.l.At<float>({r, c})), 1.0f);
    }
  }
}

TEST_P(LuSizeTest, SolveAndInverseAgreeWithTheMatrix) {
  const std::int64_t n = GetParam();
  const Tensor a = RandomMatrix(n, n, 2);
  const Tensor b = RandomMatrix(n, 3, 3);
  const Expected<Tensor> x = Solve(a, b);
  ASSERT_TRUE(x.has_value());
  EXPECT_EQ(x->shape(), (Shape{n, 3}));
  EXPECT_TRUE(AllClose(MatMul(a, *x), b, 1e-3f, 1e-3f));

  const Expected<Tensor> inverse = Inverse(a);
  ASSERT_TRUE(inverse.has_value());
  const Tensor eye = Matrix::Identity(n).ToTensor();
  EXPECT_TRUE(AllClose(MatMul(a, *inverse), eye, 1e-3f, 1e-3f));
}

INSTANTIATE_TEST_SUITE_P(Sizes, LuSizeTest, ::testing::Values(1, 2, 5, 16, 33));

TEST(LuTest, SolvesAVectorRightHandSide) {
  const Tensor a = Tensor::FromValues(Shape{2, 2}, {2, 1, 1, 3});
  const Tensor b = Tensor::FromValues(Shape{2}, {3, 5});
  const Expected<Tensor> x = Solve(a, b);
  ASSERT_TRUE(x.has_value());
  EXPECT_EQ(x->shape(), (Shape{2}));
  EXPECT_NEAR(x->At<float>({0}), 0.8f, 1e-6f);
  EXPECT_NEAR(x->At<float>({1}), 1.4f, 1e-6f);
}

TEST(LuTest, PivotsPastAZeroOnTheDiagonal) {
  const Tensor a = Tensor::FromValues(Shape{2, 2}, {0, 1, 1, 0});
  const Lu lu = LuDecompose(a);
  EXPECT_EQ(lu.perm, (std::vector<std::int64_t>{1, 0}));
  EXPECT_FLOAT_EQ(Determinant(a), -1.0f);
}

TEST(LuTest, DeterminantOfKnownMatrices) {
  EXPECT_FLOAT_EQ(Determinant(Tensor::FromValues(Shape{2, 2}, {3, 8, 4, 6})), -14.0f);
  EXPECT_FLOAT_EQ(Determinant(Tensor::FromValues(Shape{3, 3}, {6, 1, 1, 4, -2, 5, 2, 8, 7})),
                  -306.0f);
  // det(A B) = det(A) det(B).
  const Tensor a = RandomMatrix(6, 6, 4);
  const Tensor b = RandomMatrix(6, 6, 5);
  EXPECT_NEAR(Determinant(MatMul(a, b)), Determinant(a) * Determinant(b),
              1e-4f * std::abs(Determinant(a) * Determinant(b)));
}

TEST(LuTest, DetectsSingularMatrices) {
  const Tensor rank_two = Tensor::FromValues(Shape{3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  EXPECT_TRUE(LuFactor(Matrix::FromTensor(rank_two)).singular);
  EXPECT_EQ(Determinant(rank_two), 0.0f);
  EXPECT_EQ(Solve(rank_two, Tensor::FromValues(Shape{3}, {1, 2, 3})).status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(Inverse(Tensor::Zeros(Shape{2, 2})).status().code(), StatusCode::kInvalidArgument);
}

TEST(LuDeathTest, RejectsNonSquareMatrices) {
  EXPECT_DEATH(LuDecompose(Tensor::Zeros(Shape{2, 3})), "square");
}

}  // namespace
}  // namespace rml::linalg

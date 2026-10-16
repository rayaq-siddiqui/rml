#include "rml/linalg/cholesky.h"

#include <cstdint>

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

// X^T X + n I is symmetric positive definite for any X.
Tensor RandomSpd(std::int64_t n, std::uint64_t seed) {
  random::Generator gen(seed);
  const Tensor x = random::Normal(Shape{n, n}, gen);
  return Add(MatMul(x.Transpose(0, 1), x),
             Mul(Matrix::Identity(n).ToTensor(), static_cast<float>(n)));
}

class CholeskySizeTest : public ::testing::TestWithParam<std::int64_t> {};

TEST_P(CholeskySizeTest, LTimesLTransposeIsA) {
  const std::int64_t n = GetParam();
  const Tensor a = RandomSpd(n, 1);
  const Expected<Tensor> l = Cholesky(a);
  ASSERT_TRUE(l.has_value());
  EXPECT_TRUE(AllClose(MatMul(*l, l->Transpose(0, 1)), a, 1e-5f, 1e-4f));
  for (std::int64_t r = 0; r < n; ++r) {
    EXPECT_GT(l->At<float>({r, r}), 0.0f);
    for (std::int64_t c = r + 1; c < n; ++c) EXPECT_EQ(l->At<float>({r, c}), 0.0f);
  }
}

TEST_P(CholeskySizeTest, SolveMatchesTheMatrix) {
  const std::int64_t n = GetParam();
  const Tensor a = RandomSpd(n, 2);
  random::Generator gen(3);
  const Tensor b = random::Normal(Shape{n}, gen);
  const Expected<Tensor> x = CholeskySolve(a, b);
  ASSERT_TRUE(x.has_value());
  EXPECT_EQ(x->shape(), (Shape{n}));
  EXPECT_TRUE(AllClose(MatMul(a, x->Reshape(Shape{n, 1})).Reshape(Shape{n}), b, 1e-4f, 1e-4f));
}

INSTANTIATE_TEST_SUITE_P(Sizes, CholeskySizeTest, ::testing::Values(1, 3, 8, 40));

TEST(CholeskyTest, KnownFactor) {
  const Tensor a = Tensor::FromValues(Shape{3, 3}, {4, 12, -16, 12, 37, -43, -16, -43, 98});
  const Expected<Tensor> l = Cholesky(a);
  ASSERT_TRUE(l.has_value());
  EXPECT_TRUE(
      AllClose(*l, Tensor::FromValues(Shape{3, 3}, {2, 0, 0, 6, 1, 0, -8, 5, 3}), 0, 1e-6f));
}

TEST(CholeskyTest, RejectsMatricesThatAreNotPositiveDefinite) {
  // Eigenvalues 3 and -1.
  const Tensor indefinite = Tensor::FromValues(Shape{2, 2}, {1, 2, 2, 1});
  EXPECT_EQ(Cholesky(indefinite).status().code(), StatusCode::kInvalidArgument);
  // Positive semidefinite but singular.
  const Tensor singular = Tensor::FromValues(Shape{2, 2}, {1, 1, 1, 1});
  EXPECT_EQ(Cholesky(singular).status().code(), StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::linalg

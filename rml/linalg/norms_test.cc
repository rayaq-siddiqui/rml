#include "rml/linalg/norms.h"

#include <cmath>
#include <cstdint>
#include <limits>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matmul.h"
#include "rml/linalg/qr.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::linalg {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

TEST(VectorNormTest, CommonNorms) {
  const Tensor x = Tensor::FromValues(Shape{3}, {3, -4, 0});
  EXPECT_FLOAT_EQ(VectorNorm(x), 5.0f);
  EXPECT_FLOAT_EQ(VectorNorm(x, 1), 7.0f);
  EXPECT_FLOAT_EQ(VectorNorm(x, std::numeric_limits<double>::infinity()), 4.0f);
  EXPECT_NEAR(VectorNorm(x, 3), std::cbrt(91.0f), 1e-5f);
  EXPECT_EQ(VectorNorm(Tensor::Zeros(Shape{4})), 0.0f);
}

TEST(VectorNormTest, DoesNotOverflowOnLargeEntries) {
  const Tensor x = Tensor::FromValues(Shape{2}, {3e30f, 4e30f});
  EXPECT_FLOAT_EQ(VectorNorm(x), 5e30f);
}

TEST(MatrixNormTest, KnownValues) {
  const Tensor a = Tensor::FromValues(Shape{2, 2}, {1, -2, 3, 4});
  EXPECT_NEAR(MatrixNorm(a), std::sqrt(30.0f), 1e-6f);
  EXPECT_FLOAT_EQ(MatrixNorm(a, MatrixNormKind::kOne), 6.0f);
  EXPECT_FLOAT_EQ(MatrixNorm(a, MatrixNormKind::kInf), 7.0f);
  const Tensor b = Tensor::FromValues(Shape{2, 2}, {3, 0, 4, 5});
  EXPECT_NEAR(MatrixNorm(b, MatrixNormKind::kSpectral), 3 * std::sqrt(5.0f), 1e-5f);
  EXPECT_NEAR(MatrixNorm(b, MatrixNormKind::kNuclear), 4 * std::sqrt(5.0f), 1e-5f);
}

TEST(ConditionNumberTest, MeasuresSensitivity) {
  EXPECT_NEAR(ConditionNumber(Tensor::FromValues(Shape{2, 2}, {2, 0, 0, 0.5f})), 4.0f, 1e-6f);
  EXPECT_EQ(ConditionNumber(Tensor::FromValues(Shape{2, 2}, {1, 2, 2, 4})), kInf);
  // Orthogonal matrices are perfectly conditioned.
  random::Generator gen(1);
  const Tensor q = QrDecompose(random::Normal(Shape{5, 5}, gen)).q;
  EXPECT_NEAR(ConditionNumber(q), 1.0f, 1e-5f);
}

TEST(MatrixRankTest, CountsIndependentDirections) {
  EXPECT_EQ(MatrixRank(Tensor::FromValues(Shape{3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9})), 2);
  EXPECT_EQ(MatrixRank(Tensor::Zeros(Shape{2, 3})), 0);
  random::Generator gen(2);
  EXPECT_EQ(MatrixRank(random::Normal(Shape{4, 6}, gen)), 4);
  EXPECT_EQ(MatrixRank(Tensor::FromValues(Shape{2, 2}, {1, 0, 0, 1e-3f}), 1e-2), 1);
}

TEST(PseudoInverseTest, InvertsSquareAndSolvesLeastSquares) {
  random::Generator gen(3);
  const Tensor a = random::Normal(Shape{4, 4}, gen);
  const Tensor eye =
      Tensor::FromValues(Shape{4, 4}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
  EXPECT_TRUE(AllClose(MatMul(a, PseudoInverse(a)), eye, 0, 1e-4f));

  const Tensor tall = random::Normal(Shape{9, 3}, gen);
  const Tensor b = random::Normal(Shape{9}, gen);
  const Tensor via_pinv = MatMul(PseudoInverse(tall), b.Reshape(Shape{9, 1})).Reshape(Shape{3});
  EXPECT_TRUE(AllClose(via_pinv, *LeastSquares(tall, b), 1e-4f, 1e-5f));
}

TEST(PseudoInverseTest, SatisfiesThePenroseConditionsWhenRankDeficient) {
  const Tensor a = Tensor::FromValues(Shape{3, 2}, {1, 2, 2, 4, 3, 6});
  const Tensor p = PseudoInverse(a);
  EXPECT_EQ(p.shape(), (Shape{2, 3}));
  EXPECT_TRUE(AllClose(MatMul(MatMul(a, p), a), a, 1e-5f, 1e-5f));
  EXPECT_TRUE(AllClose(MatMul(MatMul(p, a), p), p, 1e-5f, 1e-5f));
}

}  // namespace
}  // namespace rml::linalg

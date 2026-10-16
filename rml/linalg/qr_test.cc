#include "rml/linalg/qr.h"

#include <algorithm>
#include <cstdint>
#include <utility>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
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

class QrShapeTest : public ::testing::TestWithParam<std::pair<std::int64_t, std::int64_t>> {};

TEST_P(QrShapeTest, QIsOrthonormalAndRIsUpperTriangular) {
  const auto [m, n] = GetParam();
  const std::int64_t k = std::min(m, n);
  const Tensor a = RandomMatrix(m, n, 1);
  const Qr qr = QrDecompose(a);
  EXPECT_EQ(qr.q.shape(), (Shape{m, k}));
  EXPECT_EQ(qr.r.shape(), (Shape{k, n}));
  EXPECT_TRUE(AllClose(MatMul(qr.q, qr.r), a, 1e-4f, 1e-4f));
  EXPECT_TRUE(
      AllClose(MatMul(qr.q.Transpose(0, 1), qr.q), Matrix::Identity(k).ToTensor(), 0, 1e-5f));
  for (std::int64_t r = 0; r < k; ++r) {
    EXPECT_GE(qr.r.At<float>({r, r}), 0.0f);
    for (std::int64_t c = 0; c < std::min(r, n); ++c) EXPECT_EQ(qr.r.At<float>({r, c}), 0.0f);
  }
}

INSTANTIATE_TEST_SUITE_P(Shapes, QrShapeTest,
                         ::testing::Values(std::pair<std::int64_t, std::int64_t>{1, 1},
                                           std::pair<std::int64_t, std::int64_t>{4, 4},
                                           std::pair<std::int64_t, std::int64_t>{10, 3},
                                           std::pair<std::int64_t, std::int64_t>{3, 7},
                                           std::pair<std::int64_t, std::int64_t>{30, 30}));

TEST(QrTest, HandlesAZeroColumn) {
  const Tensor a = Tensor::FromValues(Shape{3, 2}, {0, 1, 0, 2, 0, 3});
  const Qr qr = QrDecompose(a);
  EXPECT_TRUE(AllClose(MatMul(qr.q, qr.r), a, 0, 1e-6f));
}

TEST(LeastSquaresTest, RecoversAnExactLinearModel) {
  const Tensor a = RandomMatrix(20, 4, 2);
  const Tensor w = Tensor::FromValues(Shape{4}, {1.5f, -2, 0.25f, 3});
  const Tensor b = MatMul(a, w.Reshape(Shape{4, 1})).Reshape(Shape{20});
  const Expected<Tensor> x = LeastSquares(a, b);
  ASSERT_TRUE(x.has_value());
  EXPECT_TRUE(AllClose(*x, w, 0, 1e-5f));
}

TEST(LeastSquaresTest, ResidualIsOrthogonalToTheColumns) {
  const Tensor a = RandomMatrix(15, 3, 3);
  const Tensor b = RandomMatrix(15, 2, 4);
  const Expected<Tensor> x = LeastSquares(a, b);
  ASSERT_TRUE(x.has_value());
  EXPECT_EQ(x->shape(), (Shape{3, 2}));
  const Tensor residual = Sub(b, MatMul(a, *x));
  EXPECT_TRUE(AllClose(MatMul(a.Transpose(0, 1), residual), Tensor::Zeros(Shape{3, 2}), 0, 1e-4f));
}

TEST(LeastSquaresTest, RejectsRankDeficientAndWideMatrices) {
  const Tensor repeated = Tensor::FromValues(Shape{3, 2}, {1, 2, 2, 4, 3, 6});
  EXPECT_EQ(LeastSquares(repeated, Tensor::Zeros(Shape{3})).status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(LeastSquares(Tensor::Zeros(Shape{2, 3}), Tensor::Zeros(Shape{2})).status().code(),
            StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::linalg

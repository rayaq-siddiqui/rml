#include "rml/linalg/matmul.h"

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::linalg {
namespace {

Tensor Seq(const Shape& shape, float scale = 0.1f) {
  return Mul(Tensor::Arange(shape.NumElements()).Reshape(shape), scale);
}

TEST(DotTest, InnerProduct) {
  const Tensor a = Tensor::FromValues({3}, {1, 2, 3});
  const Tensor b = Tensor::FromValues({3}, {4, -5, 6});
  const Tensor d = Dot(a, b);
  EXPECT_EQ(d.rank(), 0);
  EXPECT_FLOAT_EQ(d.Item(), 12);
}

TEST(MatMulTest, MatrixTimesMatrix) {
  const Tensor a = Tensor::FromValues({2, 3}, {1, 2, 3, 4, 5, 6});
  const Tensor b = Tensor::FromValues({3, 2}, {7, 8, 9, 10, 11, 12});
  EXPECT_TRUE(AllClose(MatMul(a, b), Tensor::FromValues({2, 2}, {58, 64, 139, 154})));
}

TEST(MatMulTest, VectorOperandsDropTheirAxis) {
  const Tensor m = Tensor::FromValues({2, 3}, {1, 2, 3, 4, 5, 6});
  const Tensor v3 = Tensor::FromValues({3}, {1, 0, -1});
  const Tensor v2 = Tensor::FromValues({2}, {1, 1});
  const Tensor mv = MatMul(m, v3);
  EXPECT_EQ(mv.shape(), Shape({2}));
  EXPECT_TRUE(AllClose(mv, Tensor::FromValues({2}, {-2, -2})));
  const Tensor vm = MatMul(v2, m);
  EXPECT_EQ(vm.shape(), Shape({3}));
  EXPECT_TRUE(AllClose(vm, Tensor::FromValues({3}, {5, 7, 9})));
  EXPECT_EQ(MatMul(v3, v3).shape(), Shape({}));
}

TEST(MatMulTest, TransposedViewNeedsNoCopy) {
  const Tensor a = Seq({4, 3});
  const Tensor at = a.Transpose(0, 1);
  EXPECT_TRUE(AllClose(MatMul(at, a), MatMulRef(at.Contiguous(), a), 1e-5f, 1e-5f));
}

TEST(MatMulTest, BatchAxesBroadcast) {
  const Tensor a = Seq({2, 1, 3, 4});
  const Tensor b = Seq({5, 4, 2}, -0.05f);
  const Tensor c = MatMul(a, b);
  ASSERT_EQ(c.shape(), Shape({2, 5, 3, 2}));
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 5; ++j) {
      const Tensor expected = MatMulRef(a.Select(0, i).Select(0, 0), b.Select(0, j));
      EXPECT_TRUE(AllClose(c.Select(0, i).Select(0, j), expected, 1e-5f, 1e-6f))
          << "batch (" << i << ", " << j << ")";
    }
  }
}

TEST(MatMulTest, MatrixBroadcastsAgainstBatch) {
  const Tensor a = Seq({3, 2, 4});
  const Tensor w = Seq({4, 5}, 0.01f);
  const Tensor c = MatMul(a, w);
  ASSERT_EQ(c.shape(), Shape({3, 2, 5}));
  EXPECT_TRUE(AllClose(c.Reshape({6, 5}), MatMulRef(a.Reshape({6, 4}), w), 1e-5f, 1e-6f));
}

TEST(MatMulTest, LargeMatchesReference) {
  const Tensor a = Seq({65, 300}, 1e-3f);
  const Tensor b = Seq({300, 47}, -1e-3f);
  EXPECT_TRUE(AllClose(MatMul(a, b), MatMulRef(a, b), 1e-4f, 1e-4f));
}

TEST(MatMulDeathTest, RejectsMismatchedShapes) {
  EXPECT_DEATH(MatMul(Tensor::Zeros({2, 3}), Tensor::Zeros({2, 3})), "inner dimensions");
  EXPECT_DEATH(MatMul(Tensor::Zeros({2, 2, 3}), Tensor::Zeros({3, 3, 1})), "broadcast");
  EXPECT_DEATH(Dot(Tensor::Zeros({2}), Tensor::Zeros({3})), "lengths");
  EXPECT_DEATH(MatMul(Tensor::Scalar(1), Tensor::Zeros({2})), "rank");
}

}  // namespace
}  // namespace rml::linalg

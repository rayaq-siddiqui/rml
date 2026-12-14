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

// The batch of a batched x @ W folds into one product only when x's rows are
// evenly spaced; a permuted x takes the per-batch path. Both must agree.
TEST(MatMulTest, SharedWeightWithContiguousAndPermutedBatches) {
  const Tensor x = Seq({2, 3, 5, 4}, 0.01f);
  const Tensor w = Seq({4, 7}, -0.02f);
  for (const Tensor& a : {x, x.Permute({1, 0, 2, 3}), x.Transpose(2, 3).Transpose(2, 3)}) {
    const Tensor c = MatMul(a, w);
    const Tensor want = MatMulRef(a.Contiguous(), w);
    ASSERT_EQ(c.shape(), want.shape());
    EXPECT_TRUE(AllClose(c, want, 1e-5f, 1e-6f));
  }
  const Tensor rows_strided = Seq({3, 10, 4}, 0.01f).Slice(1, 0, 10, 2);  // Every other row.
  EXPECT_TRUE(
      AllClose(MatMul(rows_strided, w), MatMulRef(rows_strided.Contiguous(), w), 1e-5f, 1e-6f));
}

// Many small products, as in multi-head attention, run in parallel by batch.
TEST(MatMulTest, ManySmallBatchesMatchReference) {
  const Tensor q = Seq({4, 8, 6, 16}, 0.003f);
  const Tensor k = Seq({4, 8, 16, 6}, -0.002f);
  EXPECT_TRUE(AllClose(MatMul(q, k), MatMulRef(q, k), 1e-5f, 1e-5f));
  const Tensor k_shared_heads = Seq({1, 8, 16, 6}, 0.002f);
  EXPECT_TRUE(AllClose(MatMul(q, k_shared_heads), MatMulRef(q, k_shared_heads), 1e-5f, 1e-5f));
}

// Many large products, as in a graph layer applied over a batch with a shared
// adjacency, also run in parallel by batch.
TEST(MatMulTest, ManyLargeBatchesWithSharedLeftMatchReference) {
  const Tensor adjacency = Seq({1, 128, 256}, 1e-4f).Expand({64, 128, 256});
  const Tensor features = Seq({64, 256, 128}, -1e-4f);
  EXPECT_TRUE(AllClose(MatMul(adjacency, features), MatMulRef(adjacency, features), 1e-4f, 1e-4f));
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

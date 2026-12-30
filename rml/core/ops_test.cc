#include "rml/core/ops.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml {
namespace {

constexpr float kTol = 1e-6f;

Tensor Matrix2x3() { return Tensor::FromValues(Shape{2, 3}, {0, 1, 2, 3, 4, 5}); }

TEST(OpsTest, UnaryValues) {
  Tensor x = Tensor::FromValues(Shape{4}, {-2, -0.5f, 0, 1.5f});
  EXPECT_TRUE(AllClose(Neg(x), Tensor::FromValues(Shape{4}, {2, 0.5f, 0, -1.5f})));
  EXPECT_TRUE(AllClose(Abs(x), Tensor::FromValues(Shape{4}, {2, 0.5f, 0, 1.5f})));
  EXPECT_TRUE(AllClose(Relu(x), Tensor::FromValues(Shape{4}, {0, 0, 0, 1.5f})));
  EXPECT_TRUE(AllClose(Square(x), Tensor::FromValues(Shape{4}, {4, 0.25f, 0, 2.25f})));
  EXPECT_TRUE(AllClose(Clamp(x, -1, 1), Tensor::FromValues(Shape{4}, {-1, -0.5f, 0, 1})));
  EXPECT_NEAR(Exp(x).At<float>({3}), std::exp(1.5f), kTol);
  EXPECT_NEAR(Tanh(x).At<float>({0}), std::tanh(-2.0f), kTol);
  EXPECT_NEAR(Sigmoid(x).At<float>({2}), 0.5f, kTol);
  EXPECT_NEAR(Silu(x).At<float>({3}), 1.5f / (1 + std::exp(-1.5f)), kTol);
  // GELU reference values from the tanh approximation.
  EXPECT_NEAR(Gelu(x).At<float>({3}), 1.39957f, 1e-5f);
  EXPECT_NEAR(Gelu(x).At<float>({0}), -0.04540f, 1e-5f);
}

TEST(OpsTest, PowSqrtRsqrtLog) {
  Tensor x = Tensor::FromValues(Shape{2}, {4, 9});
  EXPECT_TRUE(AllClose(Sqrt(x), Tensor::FromValues(Shape{2}, {2, 3})));
  EXPECT_TRUE(AllClose(Rsqrt(x), Tensor::FromValues(Shape{2}, {0.5f, 1.0f / 3})));
  EXPECT_TRUE(AllClose(Pow(x, 1.5f), Tensor::FromValues(Shape{2}, {8, 27})));
  EXPECT_NEAR(Log(x).At<float>({0}), std::log(4.0f), kTol);
}

TEST(OpsTest, UnaryOnNonContiguousView) {
  Tensor t = Neg(Matrix2x3().Transpose(0, 1));
  EXPECT_EQ(t.shape(), (Shape{3, 2}));
  EXPECT_TRUE(t.IsContiguous());
  EXPECT_EQ(t.At<float>({2, 1}), -5.0f);
}

TEST(OpsTest, BinarySameShape) {
  Tensor a = Matrix2x3();
  EXPECT_TRUE(AllClose(Add(a, a), Mul(a, 2.0f)));
  EXPECT_TRUE(AllClose(Sub(a, a), Tensor::Zeros(Shape{2, 3})));
  EXPECT_TRUE(AllClose(Mul(a, a), Square(a)));
  EXPECT_TRUE(AllClose(Div(Add(a, 1.0f), Add(a, 1.0f)), Tensor::Full(Shape{2, 3}, 1)));
}

TEST(OpsTest, BroadcastRowAndColumn) {
  Tensor col = Tensor::FromValues(Shape{2, 1}, {10, 20});
  Tensor row = Tensor::FromValues(Shape{3}, {1, 2, 3});
  Tensor sum = Add(col, row);
  EXPECT_EQ(sum.shape(), (Shape{2, 3}));
  EXPECT_TRUE(AllClose(sum, Tensor::FromValues(Shape{2, 3}, {11, 12, 13, 21, 22, 23})));
  EXPECT_TRUE(AllClose(Add(Matrix2x3(), Tensor::Scalar(1)), Add(Matrix2x3(), 1.0f)));
}

TEST(OpsTest, BroadcastHigherRank) {
  Tensor a = Tensor::Arange(6).View({2, 1, 3});
  Tensor b = Tensor::Arange(4).View({4, 1});
  Tensor c = Mul(a, b);
  EXPECT_EQ(c.shape(), (Shape{2, 4, 3}));
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 3; ++k) {
        EXPECT_EQ(c.At<float>({i, j, k}), static_cast<float>((i * 3 + k) * j));
      }
    }
  }
}

TEST(OpsTest, MaximumMinimum) {
  Tensor a = Tensor::FromValues(Shape{3}, {1, 5, 3});
  Tensor b = Tensor::FromValues(Shape{3}, {4, 2, 3});
  EXPECT_TRUE(AllClose(Maximum(a, b), Tensor::FromValues(Shape{3}, {4, 5, 3})));
  EXPECT_TRUE(AllClose(Minimum(a, b), Tensor::FromValues(Shape{3}, {1, 2, 3})));
}

TEST(OpsTest, ComparisonsReturnMasks) {
  Tensor a = Tensor::FromValues(Shape{3}, {1, 2, 3});
  Tensor b = Tensor::FromValues(Shape{}, {2});
  EXPECT_TRUE(AllClose(Greater(a, b), Tensor::FromValues(Shape{3}, {0, 0, 1})));
  EXPECT_TRUE(AllClose(GreaterEqual(a, b), Tensor::FromValues(Shape{3}, {0, 1, 1})));
  EXPECT_TRUE(AllClose(Less(a, b), Tensor::FromValues(Shape{3}, {1, 0, 0})));
  EXPECT_TRUE(AllClose(LessEqual(a, b), Tensor::FromValues(Shape{3}, {1, 1, 0})));
  EXPECT_TRUE(AllClose(Equal(a, b), Tensor::FromValues(Shape{3}, {0, 1, 0})));
}

TEST(OpsTest, Sign) {
  Tensor s = Sign(Tensor::FromValues(Shape{4}, {-2.5f, 0, 3, NAN}));
  EXPECT_EQ(s.At<float>({0}), -1);
  EXPECT_EQ(s.At<float>({1}), 0);
  EXPECT_EQ(s.At<float>({2}), 1);
  EXPECT_TRUE(std::isnan(s.At<float>({3})));
}

TEST(OpsTest, WhereBroadcastsAllThree) {
  Tensor cond = Tensor::FromValues(Shape{2, 1}, {1, 0});
  Tensor a = Tensor::FromValues(Shape{3}, {1, 2, 3});
  Tensor b = Tensor::FromValues(Shape{}, {-1});
  EXPECT_TRUE(AllClose(Where(cond, a, b), Tensor::FromValues(Shape{2, 3}, {1, 2, 3, -1, -1, -1})));
  EXPECT_DEATH(Where(Tensor::Zeros(Shape{2}), a, b), "do not broadcast");
}

TEST(OpsTest, IncompatibleShapesDie) {
  EXPECT_DEATH(Add(Tensor::Zeros(Shape{2, 3}), Tensor::Zeros(Shape{2})), "do not broadcast");
  EXPECT_DEATH(Neg(Tensor::Zeros(Shape{2}, DType::kBool)), "does not support bool");
}

TEST(OpsTest, ReductionsOverEachAxis) {
  Tensor a = Matrix2x3();
  EXPECT_TRUE(AllClose(Sum(a, 0), Tensor::FromValues(Shape{3}, {3, 5, 7})));
  EXPECT_TRUE(AllClose(Sum(a, 1), Tensor::FromValues(Shape{2}, {3, 12})));
  EXPECT_TRUE(AllClose(Mean(a, -1), Tensor::FromValues(Shape{2}, {1, 4})));
  EXPECT_TRUE(AllClose(Max(a, 0), Tensor::FromValues(Shape{3}, {3, 4, 5})));
  EXPECT_TRUE(AllClose(Min(a, 1), Tensor::FromValues(Shape{2}, {0, 3})));
  EXPECT_EQ(Sum(a, 1, /*keep_dim=*/true).shape(), (Shape{2, 1}));
}

TEST(OpsTest, ReductionOverMiddleAxisOfView) {
  Tensor t = Tensor::Arange(24).View({2, 3, 4}).Transpose(0, 2);  // [4, 3, 2]
  Tensor s = Sum(t, 1);
  EXPECT_EQ(s.shape(), (Shape{4, 2}));
  for (int i = 0; i < 4; ++i) {
    for (int k = 0; k < 2; ++k) {
      float expected = 0;
      for (int j = 0; j < 3; ++j) expected += t.At<float>({i, j, k});
      EXPECT_EQ(s.At<float>({i, k}), expected);
    }
  }
}

TEST(OpsTest, ArgMaxTakesFirstMaximum) {
  Tensor a = Tensor::FromValues(Shape{2, 4}, {1, 7, 7, 0, -3, -1, -2, -1});
  Tensor idx = ArgMax(a, 1);
  EXPECT_EQ(idx.dtype(), DType::kI64);
  EXPECT_EQ(idx.At<std::int64_t>({0}), 1);
  EXPECT_EQ(idx.At<std::int64_t>({1}), 1);
  EXPECT_EQ(ArgMax(a, 0).At<std::int64_t>({3}), 0);
}

TEST(OpsTest, FullReductions) {
  Tensor a = Matrix2x3();
  EXPECT_EQ(SumAll(a), 15.0f);
  EXPECT_EQ(MeanAll(a), 2.5f);
  EXPECT_EQ(MaxAll(a.Slice(1, 0, 2)), 4.0f);
  EXPECT_EQ(SumAll(Tensor::Scalar(3)), 3.0f);
}

TEST(OpsTest, SoftmaxRowsSumToOne) {
  Tensor x = Tensor::FromValues(Shape{2, 3}, {1, 2, 3, 1000, 1000, 1000});
  Tensor p = Softmax(x, -1);
  EXPECT_TRUE(AllClose(Sum(p, 1), Tensor::Full(Shape{2}, 1), 1e-6f));
  EXPECT_NEAR(p.At<float>({1, 0}), 1.0f / 3, kTol);
  const float denom = std::exp(1.0f) + std::exp(2.0f) + std::exp(3.0f);
  EXPECT_NEAR(p.At<float>({0, 2}), std::exp(3.0f) / denom, kTol);
  EXPECT_TRUE(AllClose(Exp(LogSoftmax(x, 1)), p, 1e-5f, 1e-7f));
}

TEST(OpsTest, AllCloseTolerancesAndNaN) {
  Tensor a = Tensor::FromValues(Shape{2}, {1, 2});
  EXPECT_TRUE(AllClose(a, Tensor::FromValues(Shape{2}, {1, 2.00001f}), 1e-5f));
  EXPECT_FALSE(AllClose(a, Tensor::FromValues(Shape{2}, {1, 2.1f})));
  EXPECT_FALSE(AllClose(a, Tensor::Zeros(Shape{3})));
  const float nan = std::numeric_limits<float>::quiet_NaN();
  Tensor n = Tensor::FromValues(Shape{1}, {nan});
  EXPECT_FALSE(AllClose(n, n));
  const float inf = std::numeric_limits<float>::infinity();
  Tensor i = Tensor::FromValues(Shape{1}, {inf});
  EXPECT_TRUE(AllClose(i, i));
}

TEST(OpsTest, IndexSelectGathersRows) {
  Tensor table = Tensor::FromValues(Shape{3, 2}, {0, 1, 10, 11, 20, 21});
  std::vector<std::int32_t> ids = {2, 0, 2, 1};
  Tensor index = Tensor::FromValues<std::int32_t>(Shape{2, 2}, ids);
  Tensor out = IndexSelect(table, 0, index);
  EXPECT_EQ(out.shape(), (Shape{2, 2, 2}));
  EXPECT_TRUE(AllClose(out, Tensor::FromValues(Shape{2, 2, 2}, {20, 21, 0, 1, 20, 21, 10, 11})));
}

TEST(OpsTest, IndexSelectMiddleAxisOfStridedInput) {
  Tensor x = Tensor::Arange(24).Reshape(Shape{2, 3, 4}).Transpose(1, 2);  // [2, 4, 3]
  std::vector<std::int32_t> ids = {3, 1};
  Tensor out = IndexSelect(x, 1, Tensor::FromValues<std::int32_t>(Shape{2}, ids));
  ASSERT_EQ(out.shape(), (Shape{2, 2, 3}));
  for (std::int64_t a = 0; a < 2; ++a) {
    for (std::int64_t j = 0; j < 2; ++j) {
      for (std::int64_t c = 0; c < 3; ++c) {
        EXPECT_EQ(out.At<float>({a, j, c}), x.At<float>({a, ids[j], c}));
      }
    }
  }
}

TEST(OpsTest, IndexAddAccumulatesRepeatedIndices) {
  Tensor x = Tensor::Zeros(Shape{3, 2});
  std::vector<std::int32_t> ids = {1, 1, 0};
  Tensor src = Tensor::FromValues(Shape{3, 2}, {1, 2, 3, 4, 5, 6});
  Tensor out = IndexAdd(x, 0, Tensor::FromValues<std::int32_t>(Shape{3}, ids), src);
  EXPECT_TRUE(AllClose(out, Tensor::FromValues(Shape{3, 2}, {5, 6, 4, 6, 0, 0})));
  EXPECT_EQ(SumAll(x), 0.0f);
}

TEST(OpsTest, IndexAddIsAdjointOfIndexSelect) {
  // <IndexSelect(x), y> == <x, IndexAdd(0, y)> for any x, y.
  Tensor x = Tensor::Arange(12).Reshape(Shape{3, 4});
  std::vector<std::int32_t> ids = {3, 0, 3};
  Tensor index = Tensor::FromValues<std::int32_t>(Shape{3}, ids);
  Tensor y = Tensor::Arange(9).Reshape(Shape{3, 3});
  const float lhs = SumAll(Mul(IndexSelect(x, 1, index), y));
  const float rhs = SumAll(Mul(x, IndexAdd(Tensor::Zeros(x.shape()), 1, index, y)));
  EXPECT_FLOAT_EQ(lhs, rhs);
}

TEST(OpsTest, ConcatJoinsAlongAnAxis) {
  const Tensor a = Tensor::Arange(6).Reshape(Shape{2, 3});
  const Tensor b = Tensor::Arange(4).Reshape(Shape{2, 2});
  const Tensor rows = Tensor::FromValues(Shape{1, 3}, {7, 8, 9});
  EXPECT_TRUE(AllClose(Concat(std::vector<Tensor>{a, b}, -1),
                       Tensor::FromValues(Shape{2, 5}, {0, 1, 2, 0, 1, 3, 4, 5, 2, 3}), 0, 0));
  EXPECT_TRUE(AllClose(Concat(std::vector<Tensor>{rows, a}, 0),
                       Tensor::FromValues(Shape{3, 3}, {7, 8, 9, 0, 1, 2, 3, 4, 5}), 0, 0));
  // Strided inputs and integer dtypes.
  const Tensor at = a.Transpose(0, 1);  // [3, 2]
  const Tensor joined = Concat(std::vector<Tensor>{at, at}, 1);
  ASSERT_EQ(joined.shape(), (Shape{3, 4}));
  EXPECT_EQ(joined.At<float>({2, 3}), at.At<float>({2, 1}));
  std::vector<std::int32_t> ids = {4, 5};
  const Tensor i = Tensor::FromValues<std::int32_t>(Shape{2}, ids);
  const Tensor ii = Concat(std::vector<Tensor>{i, i, i}, 0);
  EXPECT_EQ(ii.dtype(), DType::kI32);
  EXPECT_EQ(ii.At<std::int32_t>({5}), 5);
}

TEST(OpsDeathTest, ConcatMismatch) {
  const Tensor a = Tensor::Zeros(Shape{2, 3});
  EXPECT_DEATH(Concat(std::vector<Tensor>{a, Tensor::Zeros(Shape{3, 3})}, 1), "cannot join");
  EXPECT_DEATH(Concat(std::vector<Tensor>{a, Tensor::Zeros(Shape{2, 3}, DType::kI32)}, 0),
               "cannot join");
  EXPECT_DEATH(Concat(std::span<const Tensor>(), 0), "at least one");
}

TEST(OpsDeathTest, IndexOutOfRange) {
  Tensor x = Tensor::Zeros(Shape{2, 2});
  std::vector<std::int32_t> ids = {2};
  EXPECT_DEATH(IndexSelect(x, 0, Tensor::FromValues<std::int32_t>(Shape{1}, ids)), "out of range");
  EXPECT_DEATH(IndexSelect(x, 0, Tensor::Zeros(Shape{1})), "i32 index");
}

}  // namespace
}  // namespace rml

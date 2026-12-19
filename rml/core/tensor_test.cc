#include "rml/core/tensor.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"

namespace rml {
namespace {

Tensor Matrix2x3() { return Tensor::FromValues(Shape{2, 3}, {0, 1, 2, 3, 4, 5}); }

TEST(TensorTest, EmptyIsContiguousWithRowMajorStrides) {
  Tensor t = Tensor::Empty(Shape{2, 3, 4});
  EXPECT_TRUE(t.defined());
  EXPECT_EQ(t.numel(), 24);
  EXPECT_EQ(t.strides(), (Strides{12, 4, 1}));
  EXPECT_TRUE(t.IsContiguous());
  EXPECT_EQ(t.dim(-1), 4);
}

TEST(TensorTest, DefaultTensorIsUndefined) { EXPECT_FALSE(Tensor().defined()); }

TEST(TensorTest, FactoriesFillValues) {
  Tensor z = Tensor::Zeros(Shape{3});
  Tensor f = Tensor::Full(Shape{2, 2}, 2.5f);
  Tensor a = Tensor::Arange(4);
  for (int i = 0; i < 3; ++i) EXPECT_EQ(z.At<float>({i}), 0.0f);
  EXPECT_EQ(f.At<float>({1, 1}), 2.5f);
  EXPECT_EQ(a.At<float>({3}), 3.0f);
  EXPECT_EQ(Tensor::Scalar(7).Item(), 7.0f);
  EXPECT_EQ(Tensor::Scalar(7).rank(), 0);
}

TEST(TensorTest, FullConvertsToDType) {
  Tensor h = Tensor::Full(Shape{2}, 1.5f, DType::kF16);
  EXPECT_EQ(h.At<Float16>({1}).ToFloat(), 1.5f);
  Tensor i = Tensor::Full(Shape{2}, 3.0f, DType::kI32);
  EXPECT_EQ(i.At<std::int32_t>({0}), 3);
}

TEST(TensorTest, TryEmptyReportsOutOfMemory) {
  Expected<Tensor> t = Tensor::TryEmpty(Shape{std::int64_t{1} << 40, std::int64_t{1} << 20});
  ASSERT_FALSE(t.has_value());
  EXPECT_EQ(t.status().code(), StatusCode::kOutOfMemory);
}

TEST(TensorTest, DataChecksType) {
  Tensor t = Tensor::Zeros(Shape{2});
  EXPECT_DEATH(t.data<std::int32_t>(), "type does not match");
}

TEST(TensorTest, ReshapeOfContiguousIsAView) {
  Tensor t = Matrix2x3();
  Tensor r = t.Reshape({3, -1});
  EXPECT_EQ(r.shape(), (Shape{3, 2}));
  EXPECT_TRUE(r.SharesStorageWith(t));
  r.At<float>({2, 1}) = 42;
  EXPECT_EQ(t.At<float>({1, 2}), 42.0f);
}

TEST(TensorTest, ReshapeChecksElementCount) {
  EXPECT_DEATH(Matrix2x3().Reshape(Shape{4, 2}), "number of elements");
  EXPECT_DEATH(Matrix2x3().Reshape({-1, -1}), "only one dimension");
  EXPECT_DEATH(Matrix2x3().Reshape({4, -1}), "cannot infer");
}

TEST(TensorTest, TransposeSwapsStridesWithoutCopying) {
  Tensor t = Matrix2x3();
  Tensor tt = t.Transpose(0, 1);
  EXPECT_EQ(tt.shape(), (Shape{3, 2}));
  EXPECT_EQ(tt.strides(), (Strides{1, 3}));
  EXPECT_FALSE(tt.IsContiguous());
  EXPECT_TRUE(tt.SharesStorageWith(t));
  EXPECT_EQ(tt.At<float>({2, 1}), 5.0f);
  EXPECT_EQ(tt.At<float>({1, 0}), 1.0f);
}

TEST(TensorTest, ReshapeOfNonContiguousCopies) {
  Tensor tt = Matrix2x3().Transpose(0, 1);
  Tensor flat = tt.Reshape(Shape{6});
  EXPECT_FALSE(flat.SharesStorageWith(tt));
  const std::vector<float> expected = {0, 3, 1, 4, 2, 5};
  for (int i = 0; i < 6; ++i) EXPECT_EQ(flat.At<float>({i}), expected[static_cast<size_t>(i)]);
  EXPECT_DEATH(tt.View(Shape{6}), "contiguous");
}

TEST(TensorTest, TryViewSplitsASliceWithoutCopying) {
  Tensor t = Tensor::Arange(32).View(Shape{4, 8});
  Tensor cols = t.Slice(1, 2, 6);
  std::optional<Tensor> v = cols.TryView(Shape{4, 2, 2});
  ASSERT_TRUE(v.has_value());
  EXPECT_TRUE(v->SharesStorageWith(t));
  Tensor copy = cols.Reshape(Shape{4, 2, 2});
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 2; ++j)
      for (int k = 0; k < 2; ++k) EXPECT_EQ(v->At<float>({i, j, k}), copy.At<float>({i, j, k}));
  EXPECT_FALSE(Matrix2x3().Transpose(0, 1).TryView(Shape{6}).has_value());
  EXPECT_TRUE(Matrix2x3().TryView(Shape{6})->IsContiguous());
}

TEST(TensorTest, Permute) {
  Tensor t = Tensor::Arange(24).View(Shape{2, 3, 4});
  Tensor p = t.Permute({2, 0, 1});
  EXPECT_EQ(p.shape(), (Shape{4, 2, 3}));
  EXPECT_EQ(p.At<float>({3, 1, 2}), t.At<float>({1, 2, 3}));
  EXPECT_DEATH(t.Permute({0, 0, 1}), "repeats");
}

TEST(TensorTest, SliceWithStepAndNegativeBounds) {
  Tensor t = Tensor::Arange(10);
  Tensor s = t.Slice(0, 1, -1, 3);  // 1, 4, 7
  EXPECT_EQ(s.shape(), (Shape{3}));
  EXPECT_EQ(s.At<float>({2}), 7.0f);
  EXPECT_TRUE(s.SharesStorageWith(t));
  EXPECT_EQ(t.Slice(0, 8, 100).numel(), 2);
  EXPECT_EQ(t.Slice(0, 5, 2).numel(), 0);
  EXPECT_EQ(t.Slice(0, -100, 2).numel(), 2);
}

TEST(TensorTest, SliceOfMatrixColumns) {
  Tensor s = Matrix2x3().Slice(1, 1, 3);
  EXPECT_EQ(s.shape(), (Shape{2, 2}));
  EXPECT_FALSE(s.IsContiguous());
  EXPECT_EQ(s.At<float>({1, 0}), 4.0f);
  Tensor c = s.Contiguous();
  EXPECT_TRUE(c.IsContiguous());
  EXPECT_EQ(c.At<float>({1, 1}), 5.0f);
}

TEST(TensorTest, SelectSqueezeUnsqueeze) {
  Tensor t = Matrix2x3();
  Tensor row = t.Select(0, -1);
  EXPECT_EQ(row.shape(), (Shape{3}));
  EXPECT_EQ(row.At<float>({0}), 3.0f);
  Tensor col = t.Select(1, 2);
  EXPECT_EQ(col.At<float>({1}), 5.0f);

  Tensor u = t.Unsqueeze(1);
  EXPECT_EQ(u.shape(), (Shape{2, 1, 3}));
  EXPECT_TRUE(u.IsContiguous());
  EXPECT_EQ(u.Squeeze(1).shape(), t.shape());
  EXPECT_EQ(t.Unsqueeze(-1).shape(), (Shape{2, 3, 1}));
  EXPECT_DEATH(t.Squeeze(0), "size 1");
}

TEST(TensorTest, ExpandUsesZeroStrides) {
  Tensor row = Tensor::FromValues(Shape{1, 3}, {1, 2, 3});
  Tensor e = row.Expand(Shape{4, 3});
  EXPECT_EQ(e.strides()[0], 0);
  EXPECT_EQ(e.At<float>({3, 2}), 3.0f);
  Tensor c = e.Contiguous();
  EXPECT_EQ(c.At<float>({3, 1}), 2.0f);
}

// Element (flat row-major index) of a strided view, read straight from its strides.
float ViewElement(const Tensor& t, std::int64_t flat) {
  std::int64_t offset = 0;
  for (int axis = t.rank() - 1; axis >= 0; --axis) {
    offset += (flat % t.shape()[axis]) * t.strides()[axis];
    flat /= t.shape()[axis];
  }
  return t.data<float>()[offset];
}

TEST(TensorTest, ContiguousOfViewsMatchesTheirStrides) {
  Tensor base = Tensor::Empty(Shape{64, 64, 16, 16});
  for (std::int64_t i = 0; i < base.numel(); ++i) base.data<float>()[i] = static_cast<float>(i);
  const Tensor small = Tensor::FromValues(Shape{2, 3}, {0, 1, 2, 3, 4, 5});
  const std::vector<Tensor> views = {
      // Nearest 2x upsample: both broadcast axes are innermost of their pair.
      base.Reshape(Shape{64, 64, 16, 1, 16, 1}).Expand(Shape{64, 64, 16, 2, 16, 2}),
      base.Permute({0, 2, 3, 1}),
      base.Slice(3, 1, 15, 2),
      base.Slice(0, 3, 40).Transpose(2, 3),
      small.Expand(Shape{5, 2, 3}),
      small.Reshape(Shape{2, 3, 1}).Expand(Shape{2, 3, 4}),
      small.Transpose(0, 1),
      small.Select(1, 2),
  };
  for (const Tensor& v : views) {
    const Tensor c = v.Contiguous();
    ASSERT_TRUE(c.IsContiguous());
    ASSERT_EQ(c.shape(), v.shape());
    for (std::int64_t i = 0; i < c.numel(); ++i) {
      ASSERT_EQ(c.data<float>()[i], ViewElement(v, i)) << v.shape().ToString() << " at " << i;
    }
  }
}

TEST(TensorTest, CloneIsIndependent) {
  Tensor t = Matrix2x3();
  Tensor c = t.Clone();
  EXPECT_FALSE(c.SharesStorageWith(t));
  c.At<float>({0, 0}) = 99;
  EXPECT_EQ(t.At<float>({0, 0}), 0.0f);
}

TEST(TensorTest, CopyFromWritesThroughView) {
  Tensor t = Tensor::Zeros(Shape{3, 3});
  t.Select(1, 1).CopyFrom(Tensor::FromValues(Shape{3}, {7, 8, 9}));
  EXPECT_EQ(t.At<float>({2, 1}), 9.0f);
  EXPECT_EQ(t.At<float>({2, 2}), 0.0f);
  EXPECT_DEATH(t.CopyFrom(Tensor::Zeros(Shape{3})), "shape mismatch");
}

TEST(TensorTest, ToConvertsDTypes) {
  Tensor t = Tensor::FromValues(Shape{3}, {1.5f, -2.25f, 3.0f});
  Tensor h = t.To(DType::kF16);
  EXPECT_EQ(h.dtype(), DType::kF16);
  Tensor back = h.To(DType::kF32);
  EXPECT_EQ(back.At<float>({1}), -2.25f);
  Tensor i = t.To(DType::kI32);
  EXPECT_EQ(i.At<std::int32_t>({1}), -2);
  Tensor b = t.Transpose(0, 0).To(DType::kBF16);
  EXPECT_EQ(b.At<BFloat16>({2}).ToFloat(), 3.0f);
}

TEST(TensorTest, ToOfNonContiguous) {
  Tensor h = Matrix2x3().Transpose(0, 1).To(DType::kF16);
  EXPECT_TRUE(h.IsContiguous());
  EXPECT_EQ(h.At<Float16>({2, 1}).ToFloat(), 5.0f);
}

TEST(TensorTest, FromBufferKeepsOwnerAlive) {
  auto buffer = std::make_shared<std::vector<float>>(std::vector<float>{1, 2, 3, 4});
  std::weak_ptr<std::vector<float>> weak = buffer;
  Tensor t = Tensor::FromBuffer(buffer->data(), Shape{2, 2}, DType::kF32, buffer);
  buffer.reset();
  EXPECT_FALSE(weak.expired());
  EXPECT_EQ(t.At<float>({1, 0}), 3.0f);
  t = Tensor();
  EXPECT_TRUE(weak.expired());
}

TEST(TensorTest, QuantizedViewsStayBlockAligned) {
  Tensor q = Tensor::Zeros(Shape{4, 64}, DType::kQ8_0);
  EXPECT_EQ(q.Select(0, 1).shape(), (Shape{64}));
  Tensor half = q.Slice(1, 32, 64);
  EXPECT_EQ(half.raw_data() - q.raw_data(), static_cast<std::ptrdiff_t>(sizeof(BlockQ8_0)));
  EXPECT_DEATH(q.Transpose(0, 1), "quantized");
  EXPECT_DEATH(q.Slice(1, 1, 33), "whole blocks");
  EXPECT_DEATH(q.Select(1, 0), "inside a block");
}

TEST(TensorTest, QuantizedRowSliceCopies) {
  Tensor q = Tensor::Empty(Shape{2, 64}, DType::kQ4_0);
  auto* blocks = reinterpret_cast<BlockQ4_0*>(q.raw_data());
  for (int b = 0; b < 4; ++b) blocks[b].qs[0] = static_cast<std::uint8_t>(b);
  Tensor c = q.Slice(1, 32, 64).Contiguous();
  auto* out = reinterpret_cast<BlockQ4_0*>(c.raw_data());
  EXPECT_EQ(out[0].qs[0], 1);
  EXPECT_EQ(out[1].qs[0], 3);
}

TEST(TensorTest, ToString) {
  EXPECT_EQ(Matrix2x3().ToString(), "Tensor(f32, [2, 3]) [[0, 1, 2], [3, 4, 5]]");
  EXPECT_EQ(Tensor::Scalar(1.5f).ToString(), "Tensor(f32, []) 1.5");
}

}  // namespace
}  // namespace rml

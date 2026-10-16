#include "rml/linalg/matrix.h"

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::linalg {
namespace {

TEST(MatrixTest, RoundTripsThroughTensors) {
  const Tensor t = Tensor::FromValues(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  const Matrix m = Matrix::FromTensor(t);
  EXPECT_EQ(m.rows(), 2);
  EXPECT_EQ(m.cols(), 3);
  EXPECT_EQ(m(1, 0), 4.0);
  const Tensor back = m.ToTensor();
  EXPECT_EQ(back.shape(), (Shape{2, 3}));
  EXPECT_EQ(back.At<float>({1, 2}), 6.0f);
}

TEST(MatrixTest, ReadsStridedViewsAndVectors) {
  const Tensor t = Tensor::FromValues(Shape{2, 3}, {1, 2, 3, 4, 5, 6}).Transpose(0, 1);
  const Matrix m = Matrix::FromTensor(t);
  EXPECT_EQ(m.rows(), 3);
  EXPECT_EQ(m(0, 1), 4.0);
  const Matrix v = Matrix::FromTensor(Tensor::FromValues(Shape{3}, {7, 8, 9}));
  EXPECT_EQ(v.cols(), 1);
  EXPECT_EQ(v.ColumnToTensor().shape(), (Shape{3}));
}

TEST(MatrixTest, ProductTransposeAndIdentity) {
  Matrix a(2, 2);
  a(0, 0) = 1;
  a(0, 1) = 2;
  a(1, 0) = 3;
  a(1, 1) = 4;
  const Matrix p = a * Matrix::Identity(2);
  EXPECT_EQ(p(1, 0), 3.0);
  const Matrix ata = a.Transposed() * a;
  EXPECT_EQ(ata(0, 0), 10.0);
  EXPECT_EQ(ata(0, 1), 14.0);
  EXPECT_EQ(ata(1, 1), 20.0);
  EXPECT_EQ(a.MaxAbs(), 4.0);
}

TEST(MatrixDeathTest, RejectsMismatchedProduct) {
  EXPECT_DEATH(Matrix(2, 3) * Matrix(2, 3), "shapes");
}

}  // namespace
}  // namespace rml::linalg

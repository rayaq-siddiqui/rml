#include "rml/linalg/matrix.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::linalg {

Matrix::Matrix(std::int64_t rows, std::int64_t cols)
    : rows_(rows), cols_(cols), values_(static_cast<std::size_t>(rows * cols), 0.0) {
  RML_CHECK(rows >= 0 && cols >= 0, "matrix dimensions must be non-negative");
}

Matrix Matrix::Identity(std::int64_t n) {
  Matrix m(n, n);
  for (std::int64_t i = 0; i < n; ++i) m(i, i) = 1.0;
  return m;
}

Matrix Matrix::FromTensor(const Tensor& t) {
  RML_CHECK(t.dtype() == DType::kF32, "linalg expects an f32 tensor");
  RML_CHECK(t.rank() == 1 || t.rank() == 2, "linalg expects a vector or a matrix");
  const Tensor c = t.Contiguous();
  const std::int64_t rows = c.dim(0);
  const std::int64_t cols = c.rank() == 2 ? c.dim(1) : 1;
  Matrix m(rows, cols);
  const float* src = c.data<float>();
  for (std::int64_t i = 0; i < rows * cols; ++i) m.values_[static_cast<std::size_t>(i)] = src[i];
  return m;
}

Tensor Matrix::ToTensor() const {
  Tensor t = Tensor::Empty(Shape{rows_, cols_});
  float* dst = t.data<float>();
  for (std::int64_t i = 0; i < rows_ * cols_; ++i) {
    dst[i] = static_cast<float>(values_[static_cast<std::size_t>(i)]);
  }
  return t;
}

Tensor Matrix::ColumnToTensor() const {
  RML_CHECK(cols_ == 1, "ColumnToTensor needs a single column");
  return ToTensor().Reshape(Shape{rows_});
}

Matrix Matrix::Transposed() const {
  Matrix t(cols_, rows_);
  for (std::int64_t r = 0; r < rows_; ++r) {
    for (std::int64_t c = 0; c < cols_; ++c) t(c, r) = (*this)(r, c);
  }
  return t;
}

double Matrix::MaxAbs() const {
  double max_abs = 0;
  for (double v : values_) max_abs = std::max(max_abs, std::abs(v));
  return max_abs;
}

Matrix operator*(const Matrix& a, const Matrix& b) {
  RML_CHECK(a.cols() == b.rows(), "matrix product shapes do not match");
  Matrix c(a.rows(), b.cols());
  for (std::int64_t i = 0; i < a.rows(); ++i) {
    for (std::int64_t k = 0; k < a.cols(); ++k) {
      const double aik = a(i, k);
      for (std::int64_t j = 0; j < b.cols(); ++j) c(i, j) += aik * b(k, j);
    }
  }
  return c;
}

}  // namespace rml::linalg

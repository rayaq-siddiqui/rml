#ifndef RML_LINALG_MATRIX_H_
#define RML_LINALG_MATRIX_H_

// A small dense row-major matrix of doubles, the working type of the
// decompositions in this module.
// https://rayaq.ca/ml-models/matrix-decompositions
//
// Tensors are f32, but factorizations lose digits to cancellation, so the
// decompositions copy their input into a Matrix, work in double, and convert
// the result back. Matrix is deliberately plain: no views, no expression
// templates, just rows * cols values.

#include <cstdint>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/tensor.h"

namespace rml::linalg {

class Matrix {
 public:
  Matrix() = default;
  // rows x cols of zeros.
  Matrix(std::int64_t rows, std::int64_t cols);

  static Matrix Identity(std::int64_t n);
  // Copies a rank-2 f32 tensor (any strides). A rank-1 tensor becomes a column.
  static Matrix FromTensor(const Tensor& t);
  // A contiguous rank-2 f32 tensor.
  Tensor ToTensor() const;
  // A rank-1 f32 tensor; RML_CHECKs that this is a single column.
  Tensor ColumnToTensor() const;

  std::int64_t rows() const { return rows_; }
  std::int64_t cols() const { return cols_; }
  bool square() const { return rows_ == cols_; }
  double* data() { return values_.data(); }
  const double* data() const { return values_.data(); }

  double& operator()(std::int64_t r, std::int64_t c) {
    RML_DCHECK(r >= 0 && r < rows_ && c >= 0 && c < cols_, "matrix index out of range");
    return values_[static_cast<std::size_t>(r * cols_ + c)];
  }
  double operator()(std::int64_t r, std::int64_t c) const {
    RML_DCHECK(r >= 0 && r < rows_ && c >= 0 && c < cols_, "matrix index out of range");
    return values_[static_cast<std::size_t>(r * cols_ + c)];
  }

  Matrix Transposed() const;
  // Largest absolute entry; 0 for an empty matrix.
  double MaxAbs() const;

  friend Matrix operator*(const Matrix& a, const Matrix& b);

 private:
  std::int64_t rows_ = 0;
  std::int64_t cols_ = 0;
  std::vector<double> values_;
};

}  // namespace rml::linalg

#endif  // RML_LINALG_MATRIX_H_

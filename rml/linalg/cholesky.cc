#include "rml/linalg/cholesky.h"

#include <cmath>
#include <cstdint>

#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::linalg {

Expected<Matrix> CholeskyFactor(const Matrix& a) {
  RML_CHECK(a.square(), "Cholesky needs a square matrix");
  const std::int64_t n = a.rows();
  Matrix l(n, n);
  for (std::int64_t j = 0; j < n; ++j) {
    double diagonal = a(j, j);
    for (std::int64_t k = 0; k < j; ++k) diagonal -= l(j, k) * l(j, k);
    if (!(diagonal > 0)) return InvalidArgumentError("matrix is not positive definite");
    l(j, j) = std::sqrt(diagonal);
    for (std::int64_t i = j + 1; i < n; ++i) {
      double sum = a(i, j);
      for (std::int64_t k = 0; k < j; ++k) sum -= l(i, k) * l(j, k);
      l(i, j) = sum / l(j, j);
    }
  }
  return l;
}

Matrix CholeskySolve(const Matrix& l, const Matrix& b) {
  const std::int64_t n = l.rows();
  RML_CHECK(b.rows() == n, "right-hand side has the wrong number of rows");
  Matrix x(n, b.cols());
  for (std::int64_t col = 0; col < b.cols(); ++col) {
    // L y = b, then L^T x = y.
    for (std::int64_t i = 0; i < n; ++i) {
      double sum = b(i, col);
      for (std::int64_t k = 0; k < i; ++k) sum -= l(i, k) * x(k, col);
      x(i, col) = sum / l(i, i);
    }
    for (std::int64_t i = n - 1; i >= 0; --i) {
      double sum = x(i, col);
      for (std::int64_t k = i + 1; k < n; ++k) sum -= l(k, i) * x(k, col);
      x(i, col) = sum / l(i, i);
    }
  }
  return x;
}

Expected<Tensor> Cholesky(const Tensor& a) {
  RML_CHECK(a.rank() == 2, "Cholesky needs a matrix");
  RML_ASSIGN_OR_RETURN(const Matrix l, CholeskyFactor(Matrix::FromTensor(a)));
  return l.ToTensor();
}

Expected<Tensor> CholeskySolve(const Tensor& a, const Tensor& b) {
  RML_CHECK(a.rank() == 2, "CholeskySolve needs a matrix");
  RML_CHECK(b.rank() == 1 || b.rank() == 2, "right-hand side must be a vector or a matrix");
  RML_CHECK(b.dim(0) == a.dim(0), "right-hand side has the wrong number of rows");
  RML_ASSIGN_OR_RETURN(const Matrix l, CholeskyFactor(Matrix::FromTensor(a)));
  const Matrix x = CholeskySolve(l, Matrix::FromTensor(b));
  return b.rank() == 1 ? x.ColumnToTensor() : x.ToTensor();
}

}  // namespace rml::linalg

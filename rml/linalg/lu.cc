#include "rml/linalg/lu.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::linalg {

LuFactors LuFactor(Matrix a) {
  RML_CHECK(a.square(), "LU needs a square matrix");
  const std::int64_t n = a.rows();
  LuFactors f;
  f.perm.resize(static_cast<std::size_t>(n));
  std::iota(f.perm.begin(), f.perm.end(), 0);
  // Pivots this small relative to A are rounding noise from a singular matrix.
  const double tolerance =
      a.MaxAbs() * static_cast<double>(n) * 64 * std::numeric_limits<double>::epsilon();

  for (std::int64_t k = 0; k < n; ++k) {
    std::int64_t pivot = k;
    for (std::int64_t r = k + 1; r < n; ++r) {
      if (std::abs(a(r, k)) > std::abs(a(pivot, k))) pivot = r;
    }
    if (pivot != k) {
      for (std::int64_t c = 0; c < n; ++c) std::swap(a(k, c), a(pivot, c));
      std::swap(f.perm[static_cast<std::size_t>(k)], f.perm[static_cast<std::size_t>(pivot)]);
      f.sign = -f.sign;
    }
    if (std::abs(a(k, k)) <= tolerance) {
      f.singular = true;
      continue;
    }
    for (std::int64_t r = k + 1; r < n; ++r) {
      const double multiplier = a(r, k) / a(k, k);
      a(r, k) = multiplier;
      for (std::int64_t c = k + 1; c < n; ++c) a(r, c) -= multiplier * a(k, c);
    }
  }
  f.lu = std::move(a);
  return f;
}

Expected<Matrix> LuSolve(const LuFactors& f, const Matrix& b) {
  const std::int64_t n = f.lu.rows();
  RML_CHECK(b.rows() == n, "right-hand side has the wrong number of rows");
  if (f.singular) return InvalidArgumentError("matrix is singular");
  Matrix x(n, b.cols());
  for (std::int64_t col = 0; col < b.cols(); ++col) {
    // Forward substitution with unit-diagonal L, on the permuted b.
    for (std::int64_t i = 0; i < n; ++i) {
      double sum = b(f.perm[static_cast<std::size_t>(i)], col);
      for (std::int64_t j = 0; j < i; ++j) sum -= f.lu(i, j) * x(j, col);
      x(i, col) = sum;
    }
    // Back substitution with U.
    for (std::int64_t i = n - 1; i >= 0; --i) {
      double sum = x(i, col);
      for (std::int64_t j = i + 1; j < n; ++j) sum -= f.lu(i, j) * x(j, col);
      x(i, col) = sum / f.lu(i, i);
    }
  }
  return x;
}

Lu LuDecompose(const Tensor& a) {
  RML_CHECK(a.rank() == 2, "LU needs a matrix");
  const LuFactors f = LuFactor(Matrix::FromTensor(a));
  const std::int64_t n = f.lu.rows();
  Matrix l = Matrix::Identity(n);
  Matrix u(n, n);
  for (std::int64_t r = 0; r < n; ++r) {
    for (std::int64_t c = 0; c < n; ++c) {
      if (c < r) {
        l(r, c) = f.lu(r, c);
      } else {
        u(r, c) = f.lu(r, c);
      }
    }
  }
  return {l.ToTensor(), u.ToTensor(), f.perm};
}

float Determinant(const Tensor& a) {
  RML_CHECK(a.rank() == 2, "determinant needs a matrix");
  const LuFactors f = LuFactor(Matrix::FromTensor(a));
  if (f.singular) return 0.0f;
  double det = f.sign;
  for (std::int64_t i = 0; i < f.lu.rows(); ++i) det *= f.lu(i, i);
  return static_cast<float>(det);
}

Expected<Tensor> Solve(const Tensor& a, const Tensor& b) {
  RML_CHECK(a.rank() == 2, "Solve needs a matrix");
  RML_CHECK(b.rank() == 1 || b.rank() == 2, "right-hand side must be a vector or a matrix");
  RML_CHECK(b.dim(0) == a.dim(0), "right-hand side has the wrong number of rows");
  RML_ASSIGN_OR_RETURN(const Matrix x,
                       LuSolve(LuFactor(Matrix::FromTensor(a)), Matrix::FromTensor(b)));
  return b.rank() == 1 ? x.ColumnToTensor() : x.ToTensor();
}

Expected<Tensor> Inverse(const Tensor& a) {
  RML_CHECK(a.rank() == 2, "Inverse needs a matrix");
  const LuFactors f = LuFactor(Matrix::FromTensor(a));
  RML_ASSIGN_OR_RETURN(const Matrix inverse, LuSolve(f, Matrix::Identity(f.lu.rows())));
  return inverse.ToTensor();
}

}  // namespace rml::linalg

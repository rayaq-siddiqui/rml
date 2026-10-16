#include "rml/linalg/qr.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::linalg {
namespace {

// Applies H = I - 2 v v^T (v a unit vector over rows first..m-1) to columns
// [col_begin, cols) of m.
void Reflect(const std::vector<double>& v, std::int64_t first, std::int64_t col_begin, Matrix& m) {
  for (std::int64_t c = col_begin; c < m.cols(); ++c) {
    double dot = 0;
    for (std::int64_t i = first; i < m.rows(); ++i) {
      dot += v[static_cast<std::size_t>(i - first)] * m(i, c);
    }
    for (std::int64_t i = first; i < m.rows(); ++i) {
      m(i, c) -= 2 * dot * v[static_cast<std::size_t>(i - first)];
    }
  }
}

}  // namespace

QrFactors QrFactor(const Matrix& a) {
  const std::int64_t m = a.rows();
  const std::int64_t n = a.cols();
  const std::int64_t k = std::min(m, n);
  Matrix r = a;
  std::vector<std::vector<double>> reflectors(static_cast<std::size_t>(k));

  for (std::int64_t j = 0; j < k; ++j) {
    std::vector<double> v(static_cast<std::size_t>(m - j));
    double norm = 0;
    for (std::int64_t i = j; i < m; ++i) {
      v[static_cast<std::size_t>(i - j)] = r(i, j);
      norm += r(i, j) * r(i, j);
    }
    norm = std::sqrt(norm);
    if (norm == 0) continue;
    // Reflect onto -sign(x0) ||x|| e1 so v = x - alpha e1 never cancels.
    const double alpha = r(j, j) > 0 ? -norm : norm;
    v[0] -= alpha;
    double v_norm = 0;
    for (double x : v) v_norm += x * x;
    v_norm = std::sqrt(v_norm);
    for (double& x : v) x /= v_norm;
    Reflect(v, j, j, r);
    for (std::int64_t i = j + 1; i < m; ++i) r(i, j) = 0;
    reflectors[static_cast<std::size_t>(j)] = std::move(v);
  }

  // Q = H_0 H_1 ... H_{k-1} applied to the first k columns of the identity.
  Matrix q(m, k);
  for (std::int64_t i = 0; i < k; ++i) q(i, i) = 1;
  for (std::int64_t j = k - 1; j >= 0; --j) {
    const std::vector<double>& v = reflectors[static_cast<std::size_t>(j)];
    if (!v.empty()) Reflect(v, j, 0, q);
  }

  Matrix reduced_r(k, n);
  for (std::int64_t i = 0; i < k; ++i) {
    const double sign = r(i, i) < 0 ? -1.0 : 1.0;
    for (std::int64_t c = i; c < n; ++c) reduced_r(i, c) = sign * r(i, c);
    for (std::int64_t row = 0; row < m; ++row) q(row, i) *= sign;
  }
  return {std::move(q), std::move(reduced_r)};
}

Qr QrDecompose(const Tensor& a) {
  RML_CHECK(a.rank() == 2, "QR needs a matrix");
  const QrFactors f = QrFactor(Matrix::FromTensor(a));
  return {f.q.ToTensor(), f.r.ToTensor()};
}

Expected<Tensor> LeastSquares(const Tensor& a, const Tensor& b) {
  RML_CHECK(a.rank() == 2, "LeastSquares needs a matrix");
  RML_CHECK(b.rank() == 1 || b.rank() == 2, "right-hand side must be a vector or a matrix");
  RML_CHECK(b.dim(0) == a.dim(0), "right-hand side has the wrong number of rows");
  const std::int64_t n = a.dim(1);
  if (a.dim(0) < n)
    return InvalidArgumentError("least squares needs at least as many rows as columns");
  const QrFactors f = QrFactor(Matrix::FromTensor(a));
  const double tolerance =
      f.r.MaxAbs() * static_cast<double>(a.dim(0)) * 64 * std::numeric_limits<double>::epsilon();
  for (std::int64_t i = 0; i < n; ++i) {
    if (std::abs(f.r(i, i)) <= tolerance) return InvalidArgumentError("matrix is rank deficient");
  }
  // R x = Q^T b, by back substitution.
  Matrix x = f.q.Transposed() * Matrix::FromTensor(b);
  for (std::int64_t col = 0; col < x.cols(); ++col) {
    for (std::int64_t i = n - 1; i >= 0; --i) {
      double sum = x(i, col);
      for (std::int64_t j = i + 1; j < n; ++j) sum -= f.r(i, j) * x(j, col);
      x(i, col) = sum / f.r(i, i);
    }
  }
  return b.rank() == 1 ? x.ColumnToTensor() : x.ToTensor();
}

}  // namespace rml::linalg

#include "rml/linalg/svd.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::linalg {
namespace {

constexpr int kMaxSweeps = 100;

double ColumnDot(const Matrix& m, std::int64_t p, std::int64_t q) {
  double sum = 0;
  for (std::int64_t i = 0; i < m.rows(); ++i) sum += m(i, p) * m(i, q);
  return sum;
}

void RotateColumns(Matrix& m, std::int64_t p, std::int64_t q, double c, double s) {
  for (std::int64_t i = 0; i < m.rows(); ++i) {
    const double mp = m(i, p);
    const double mq = m(i, q);
    m(i, p) = c * mp - s * mq;
    m(i, q) = s * mp + c * mq;
  }
}

// Replaces column `col` of u (assumed zero) with a unit vector orthogonal to
// every other column, by Gram-Schmidt on the standard basis.
void CompleteColumn(Matrix& u, std::int64_t col) {
  for (std::int64_t e = 0; e < u.rows(); ++e) {
    std::vector<double> x(static_cast<std::size_t>(u.rows()), 0.0);
    x[static_cast<std::size_t>(e)] = 1;
    for (std::int64_t other = 0; other < u.cols(); ++other) {
      if (other == col) continue;
      double dot = 0;
      for (std::int64_t i = 0; i < u.rows(); ++i)
        dot += u(i, other) * x[static_cast<std::size_t>(i)];
      for (std::int64_t i = 0; i < u.rows(); ++i)
        x[static_cast<std::size_t>(i)] -= dot * u(i, other);
    }
    double norm = 0;
    for (double xi : x) norm += xi * xi;
    norm = std::sqrt(norm);
    // Some basis vector keeps at least 1/sqrt(m) of its length; 0.5 is safe.
    if (norm > 0.5) {
      for (std::int64_t i = 0; i < u.rows(); ++i) u(i, col) = x[static_cast<std::size_t>(i)] / norm;
      return;
    }
  }
}

SvdFactors TallSvd(Matrix u) {
  const std::int64_t n = u.cols();
  Matrix v = Matrix::Identity(n);
  const double eps = std::numeric_limits<double>::epsilon();

  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    bool rotated = false;
    for (std::int64_t p = 0; p < n; ++p) {
      for (std::int64_t q = p + 1; q < n; ++q) {
        const double alpha = ColumnDot(u, p, p);
        const double beta = ColumnDot(u, q, q);
        const double gamma = ColumnDot(u, p, q);
        if (gamma == 0 || std::abs(gamma) <= eps * std::sqrt(alpha * beta)) continue;
        rotated = true;
        // The same angle as a symmetric Jacobi step on [[alpha, gamma], [gamma, beta]].
        const double zeta = (beta - alpha) / (2 * gamma);
        const double t = (zeta >= 0 ? 1.0 : -1.0) / (std::abs(zeta) + std::hypot(zeta, 1.0));
        const double c = 1 / std::hypot(t, 1.0);
        const double s = t * c;
        RotateColumns(u, p, q, c, s);
        RotateColumns(v, p, q, c, s);
      }
    }
    if (!rotated) break;
  }

  std::vector<double> norms(static_cast<std::size_t>(n));
  for (std::int64_t j = 0; j < n; ++j)
    norms[static_cast<std::size_t>(j)] = std::sqrt(ColumnDot(u, j, j));
  std::vector<std::int64_t> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::int64_t i, std::int64_t j) {
    return norms[static_cast<std::size_t>(i)] > norms[static_cast<std::size_t>(j)];
  });

  SvdFactors f{Matrix(u.rows(), n), std::vector<double>(static_cast<std::size_t>(n)), Matrix(n, n)};
  const double largest = n > 0 ? norms[static_cast<std::size_t>(order[0])] : 0;
  const double zero_tolerance = largest * static_cast<double>(u.rows()) * eps;
  std::vector<std::int64_t> null_columns;
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t src = order[static_cast<std::size_t>(i)];
    const double sigma = norms[static_cast<std::size_t>(src)];
    std::int64_t biggest = 0;
    for (std::int64_t k = 1; k < n; ++k) {
      if (std::abs(v(k, src)) > std::abs(v(biggest, src))) biggest = k;
    }
    const double sign = v(biggest, src) < 0 ? -1.0 : 1.0;
    for (std::int64_t k = 0; k < n; ++k) f.v(k, i) = sign * v(k, src);
    if (sigma > zero_tolerance) {
      f.s[static_cast<std::size_t>(i)] = sigma;
      for (std::int64_t k = 0; k < u.rows(); ++k) f.u(k, i) = sign * u(k, src) / sigma;
    } else {
      null_columns.push_back(i);
    }
  }
  for (std::int64_t col : null_columns) CompleteColumn(f.u, col);
  return f;
}

}  // namespace

SvdFactors SvdFactor(const Matrix& a) {
  if (a.rows() >= a.cols()) return TallSvd(a);
  // A^T = V S U^T, so the SVD of a wide matrix is the transposed SVD of a tall one.
  SvdFactors f = TallSvd(a.Transposed());
  std::swap(f.u, f.v);
  // Restore the sign convention on the new v.
  for (std::int64_t i = 0; i < f.v.cols(); ++i) {
    std::int64_t biggest = 0;
    for (std::int64_t k = 1; k < f.v.rows(); ++k) {
      if (std::abs(f.v(k, i)) > std::abs(f.v(biggest, i))) biggest = k;
    }
    if (f.v(biggest, i) < 0) {
      for (std::int64_t k = 0; k < f.v.rows(); ++k) f.v(k, i) = -f.v(k, i);
      for (std::int64_t k = 0; k < f.u.rows(); ++k) f.u(k, i) = -f.u(k, i);
    }
  }
  return f;
}

Svd SvdDecompose(const Tensor& a) {
  RML_CHECK(a.rank() == 2, "SVD needs a matrix");
  const SvdFactors f = SvdFactor(Matrix::FromTensor(a));
  Tensor s = Tensor::Empty(Shape{static_cast<std::int64_t>(f.s.size())});
  for (std::size_t i = 0; i < f.s.size(); ++i) s.data<float>()[i] = static_cast<float>(f.s[i]);
  return {f.u.ToTensor(), s, f.v.Transposed().ToTensor()};
}

Tensor SingularValues(const Tensor& a) { return SvdDecompose(a).s; }

}  // namespace rml::linalg

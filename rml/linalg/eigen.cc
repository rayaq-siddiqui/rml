#include "rml/linalg/eigen.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::linalg {
namespace {

constexpr int kMaxSweeps = 100;

double OffDiagonalSquares(const Matrix& a) {
  double sum = 0;
  for (std::int64_t r = 0; r < a.rows(); ++r) {
    for (std::int64_t c = 0; c < a.cols(); ++c) {
      if (r != c) sum += a(r, c) * a(r, c);
    }
  }
  return sum;
}

}  // namespace

EigenFactors SymmetricEigenFactor(const Matrix& lower) {
  RML_CHECK(lower.square(), "eigendecomposition needs a square matrix");
  const std::int64_t n = lower.rows();
  Matrix a(n, n);
  double total = 0;
  for (std::int64_t r = 0; r < n; ++r) {
    for (std::int64_t c = 0; c <= r; ++c) {
      a(r, c) = a(c, r) = lower(r, c);
      total += (r == c ? 1 : 2) * lower(r, c) * lower(r, c);
    }
  }
  Matrix v = Matrix::Identity(n);
  const double eps = std::numeric_limits<double>::epsilon();
  const double target = eps * eps * total;

  for (int sweep = 0; sweep < kMaxSweeps && OffDiagonalSquares(a) > target; ++sweep) {
    for (std::int64_t p = 0; p < n; ++p) {
      for (std::int64_t q = p + 1; q < n; ++q) {
        if (a(p, q) == 0) continue;
        // The rotation angle phi solves cot(2 phi) = theta; t = tan(phi) is
        // the smaller root of t^2 + 2 theta t - 1 = 0, keeping |phi| <= pi/4.
        const double theta = (a(q, q) - a(p, p)) / (2 * a(p, q));
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::hypot(theta, 1.0));
        const double c = 1 / std::hypot(t, 1.0);
        const double s = t * c;
        for (std::int64_t k = 0; k < n; ++k) {
          const double akp = a(k, p);
          const double akq = a(k, q);
          a(k, p) = c * akp - s * akq;
          a(k, q) = s * akp + c * akq;
        }
        for (std::int64_t k = 0; k < n; ++k) {
          const double apk = a(p, k);
          const double aqk = a(q, k);
          a(p, k) = c * apk - s * aqk;
          a(q, k) = s * apk + c * aqk;
        }
        for (std::int64_t k = 0; k < n; ++k) {
          const double vkp = v(k, p);
          const double vkq = v(k, q);
          v(k, p) = c * vkp - s * vkq;
          v(k, q) = s * vkp + c * vkq;
        }
      }
    }
  }

  std::vector<std::int64_t> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::int64_t i, std::int64_t j) { return a(i, i) < a(j, j); });
  EigenFactors f{std::vector<double>(static_cast<std::size_t>(n)), Matrix(n, n)};
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t src = order[static_cast<std::size_t>(i)];
    f.values[static_cast<std::size_t>(i)] = a(src, src);
    std::int64_t largest = 0;
    for (std::int64_t k = 1; k < n; ++k) {
      if (std::abs(v(k, src)) > std::abs(v(largest, src))) largest = k;
    }
    const double sign = v(largest, src) < 0 ? -1.0 : 1.0;
    for (std::int64_t k = 0; k < n; ++k) f.vectors(k, i) = sign * v(k, src);
  }
  return f;
}

SymmetricEigen SymmetricEigenDecompose(const Tensor& a) {
  RML_CHECK(a.rank() == 2, "eigendecomposition needs a matrix");
  const EigenFactors f = SymmetricEigenFactor(Matrix::FromTensor(a));
  Tensor values = Tensor::Empty(Shape{static_cast<std::int64_t>(f.values.size())});
  for (std::size_t i = 0; i < f.values.size(); ++i) {
    values.data<float>()[i] = static_cast<float>(f.values[i]);
  }
  return {values, f.vectors.ToTensor()};
}

}  // namespace rml::linalg

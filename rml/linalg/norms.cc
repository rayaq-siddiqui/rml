#include "rml/linalg/norms.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"
#include "rml/linalg/svd.h"

namespace rml::linalg {
namespace {

double DefaultRankTolerance(const Matrix& a, const SvdFactors& svd) {
  const double largest = svd.s.empty() ? 0 : svd.s.front();
  return largest * static_cast<double>(std::max(a.rows(), a.cols())) *
         std::numeric_limits<float>::epsilon();
}

}  // namespace

float VectorNorm(const Tensor& x, double p) {
  RML_CHECK(x.dtype() == DType::kF32, "VectorNorm expects an f32 tensor");
  RML_CHECK(p >= 1, "VectorNorm needs p >= 1");
  const Tensor c = x.Contiguous();
  const float* v = c.data<float>();
  double result = 0;
  if (std::isinf(p)) {
    for (std::int64_t i = 0; i < c.numel(); ++i) result = std::max(result, std::abs(double{v[i]}));
    return static_cast<float>(result);
  }
  // Scale by the largest entry so |x|^p cannot overflow or underflow.
  double scale = 0;
  for (std::int64_t i = 0; i < c.numel(); ++i) scale = std::max(scale, std::abs(double{v[i]}));
  if (scale == 0) return 0.0f;
  for (std::int64_t i = 0; i < c.numel(); ++i) result += std::pow(std::abs(v[i]) / scale, p);
  return static_cast<float>(scale * std::pow(result, 1 / p));
}

float MatrixNorm(const Tensor& a, MatrixNormKind kind) {
  RML_CHECK(a.rank() == 2, "MatrixNorm needs a matrix");
  const Matrix m = Matrix::FromTensor(a);
  double result = 0;
  switch (kind) {
    case MatrixNormKind::kFrobenius:
      return VectorNorm(a, 2);
    case MatrixNormKind::kOne:
      for (std::int64_t c = 0; c < m.cols(); ++c) {
        double sum = 0;
        for (std::int64_t r = 0; r < m.rows(); ++r) sum += std::abs(m(r, c));
        result = std::max(result, sum);
      }
      break;
    case MatrixNormKind::kInf:
      for (std::int64_t r = 0; r < m.rows(); ++r) {
        double sum = 0;
        for (std::int64_t c = 0; c < m.cols(); ++c) sum += std::abs(m(r, c));
        result = std::max(result, sum);
      }
      break;
    case MatrixNormKind::kSpectral: {
      const SvdFactors svd = SvdFactor(m);
      result = svd.s.empty() ? 0 : svd.s.front();
      break;
    }
    case MatrixNormKind::kNuclear:
      for (double s : SvdFactor(m).s) result += s;
      break;
  }
  return static_cast<float>(result);
}

float ConditionNumber(const Tensor& a) {
  RML_CHECK(a.rank() == 2, "ConditionNumber needs a matrix");
  const SvdFactors svd = SvdFactor(Matrix::FromTensor(a));
  if (svd.s.empty() || svd.s.back() == 0) return std::numeric_limits<float>::infinity();
  return static_cast<float>(svd.s.front() / svd.s.back());
}

std::int64_t MatrixRank(const Tensor& a, double tolerance) {
  RML_CHECK(a.rank() == 2, "MatrixRank needs a matrix");
  const Matrix m = Matrix::FromTensor(a);
  const SvdFactors svd = SvdFactor(m);
  if (tolerance < 0) tolerance = DefaultRankTolerance(m, svd);
  return std::count_if(svd.s.begin(), svd.s.end(), [&](double s) { return s > tolerance; });
}

Tensor PseudoInverse(const Tensor& a) {
  RML_CHECK(a.rank() == 2, "PseudoInverse needs a matrix");
  const Matrix m = Matrix::FromTensor(a);
  const SvdFactors svd = SvdFactor(m);
  const double tolerance = DefaultRankTolerance(m, svd);
  Matrix scaled_v = svd.v;
  for (std::int64_t i = 0; i < scaled_v.cols(); ++i) {
    const double s = svd.s[static_cast<std::size_t>(i)];
    const double inverse = s > tolerance ? 1 / s : 0;
    for (std::int64_t r = 0; r < scaled_v.rows(); ++r) scaled_v(r, i) *= inverse;
  }
  return (scaled_v * svd.u.Transposed()).ToTensor();
}

}  // namespace rml::linalg

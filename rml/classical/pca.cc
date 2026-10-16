#include "rml/classical/pca.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rml/classical/common.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"
#include "rml/linalg/svd.h"

namespace rml::classical {

Status Pca::Fit(const Tensor& x) {
  linalg::Matrix xc = internal::Features(x);
  const std::int64_t n = xc.rows();
  const std::int64_t d = xc.cols();
  if (n < 2) return InvalidArgumentError("PCA needs at least two rows");
  const std::int64_t rank = std::min(n, d);
  const std::int64_t c = options_.num_components < 0 ? rank : options_.num_components;
  if (c == 0 || c > rank) {
    return InvalidArgumentError("num_components must be in [1, min(n, d)]");
  }

  std::vector<double> mean(static_cast<std::size_t>(d));
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = 0; j < d; ++j) mean[static_cast<std::size_t>(j)] += xc(i, j);
  }
  for (double& m : mean) m /= static_cast<double>(n);
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = 0; j < d; ++j) xc(i, j) -= mean[static_cast<std::size_t>(j)];
  }

  const linalg::SvdFactors svd = linalg::SvdFactor(xc);
  const double dof = static_cast<double>(n - 1);
  double total = 0;
  for (double s : svd.s) total += s * s / dof;

  components_ = Tensor::Empty(Shape{c, d});
  std::vector<double> variance(static_cast<std::size_t>(c));
  std::vector<double> ratio(variance.size());
  std::vector<double> singular(variance.size());
  for (std::int64_t k = 0; k < c; ++k) {
    const double s = svd.s[static_cast<std::size_t>(k)];
    singular[static_cast<std::size_t>(k)] = s;
    variance[static_cast<std::size_t>(k)] = s * s / dof;
    ratio[static_cast<std::size_t>(k)] = total > 0 ? s * s / dof / total : 0;
    for (std::int64_t j = 0; j < d; ++j) {
      components_.data<float>()[k * d + j] = static_cast<float>(svd.v(j, k));
    }
  }
  explained_variance_ = internal::VectorTensor(variance);
  explained_variance_ratio_ = internal::VectorTensor(ratio);
  singular_values_ = internal::VectorTensor(singular);
  mean_ = internal::VectorTensor(mean);
  return OkStatus();
}

Tensor Pca::Transform(const Tensor& x) const {
  RML_CHECK(components_.defined(), "Transform called before Fit");
  const std::int64_t c = components_.dim(0);
  const std::int64_t d = components_.dim(1);
  const linalg::Matrix data = internal::Features(x, d);
  const float* v = components_.data<float>();
  const float* mu = mean_.data<float>();
  const float* var = explained_variance_.data<float>();
  Tensor z = Tensor::Empty(Shape{data.rows(), c});
  for (std::int64_t i = 0; i < data.rows(); ++i) {
    for (std::int64_t k = 0; k < c; ++k) {
      double s = 0;
      for (std::int64_t j = 0; j < d; ++j) s += (data(i, j) - mu[j]) * v[k * d + j];
      if (options_.whiten) s = var[k] > 0 ? s / std::sqrt(static_cast<double>(var[k])) : 0;
      z.data<float>()[i * c + k] = static_cast<float>(s);
    }
  }
  return z;
}

Tensor Pca::InverseTransform(const Tensor& z) const {
  RML_CHECK(components_.defined(), "InverseTransform called before Fit");
  const std::int64_t c = components_.dim(0);
  const std::int64_t d = components_.dim(1);
  const linalg::Matrix proj = internal::Features(z, c);
  const float* v = components_.data<float>();
  const float* mu = mean_.data<float>();
  const float* var = explained_variance_.data<float>();
  Tensor x = Tensor::Empty(Shape{proj.rows(), d});
  for (std::int64_t i = 0; i < proj.rows(); ++i) {
    for (std::int64_t j = 0; j < d; ++j) {
      double s = mu[j];
      for (std::int64_t k = 0; k < c; ++k) {
        const double scale = options_.whiten ? std::sqrt(static_cast<double>(var[k])) : 1.0;
        s += proj(i, k) * scale * v[k * d + j];
      }
      x.data<float>()[i * d + j] = static_cast<float>(s);
    }
  }
  return x;
}

}  // namespace rml::classical

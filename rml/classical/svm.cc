#include "rml/classical/svm.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "rml/classical/common.h"
#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::classical {
namespace {

// LIBSVM's floor on the curvature K_ii + K_jj - 2 K_ij along a step, which is
// zero for duplicate points or a degenerate kernel.
constexpr double kMinCurvature = 1e-12;

double ScaledGamma(const linalg::Matrix& x) {
  const std::int64_t count = x.rows() * x.cols();
  double mean = 0;
  for (std::int64_t i = 0; i < count; ++i) mean += x.data()[i];
  mean /= static_cast<double>(count);
  double variance = 0;
  for (std::int64_t i = 0; i < count; ++i) {
    variance += (x.data()[i] - mean) * (x.data()[i] - mean);
  }
  variance /= static_cast<double>(count);
  return variance > 0 ? 1 / (static_cast<double>(x.cols()) * variance) : 1.0;
}

}  // namespace

double SupportVectorClassifier::KernelValue(const double* a, const double* b) const {
  if (options_.kernel == Kernel::kRbf) {
    double distance = 0;
    for (std::int64_t k = 0; k < num_features_; ++k) distance += (a[k] - b[k]) * (a[k] - b[k]);
    return std::exp(-gamma_ * distance);
  }
  double dot = 0;
  for (std::int64_t k = 0; k < num_features_; ++k) dot += a[k] * b[k];
  if (options_.kernel == Kernel::kLinear) return dot;
  return std::pow(gamma_ * dot + options_.coef0, options_.degree);
}

Status SupportVectorClassifier::Fit(const Tensor& x, const Tensor& y) {
  RML_CHECK(options_.c > 0, "C must be positive");
  RML_CHECK(options_.tolerance > 0, "tolerance must be positive");
  const linalg::Matrix features = internal::Features(x);
  const std::int64_t n = features.rows();
  const std::vector<std::int32_t> labels = internal::ClassLabels(y, n);
  if (internal::NumClasses(labels) > 2) {
    return InvalidArgumentError("SupportVectorClassifier takes labels 0 and 1");
  }
  std::vector<double> sign(static_cast<std::size_t>(n));
  bool has_negative = false, has_positive = false;
  for (std::int64_t i = 0; i < n; ++i) {
    const bool positive = labels[static_cast<std::size_t>(i)] == 1;
    sign[static_cast<std::size_t>(i)] = positive ? 1 : -1;
    (positive ? has_positive : has_negative) = true;
  }
  if (!has_negative || !has_positive) {
    return InvalidArgumentError("SupportVectorClassifier needs both classes");
  }
  num_features_ = features.cols();
  gamma_ = options_.gamma > 0 ? options_.gamma : ScaledGamma(features);

  linalg::Matrix kernel(n, n);
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = 0; j <= i; ++j) {
      kernel(i, j) = kernel(j, i) =
          KernelValue(features.data() + i * num_features_, features.data() + j * num_features_);
    }
  }

  // The dual objective's gradient, Q alpha - 1 with Q_ij = y_i y_j K_ij, kept
  // up to date as alpha changes; alpha = 0 is feasible.
  const double c = options_.c;
  std::vector<double> alpha(static_cast<std::size_t>(n), 0.0);
  std::vector<double> gradient(static_cast<std::size_t>(n), -1.0);
  auto at = [](std::vector<double>& v, std::int64_t i) -> double& {
    return v[static_cast<std::size_t>(i)];
  };
  // Indices whose alpha can move so that y_t alpha_t rises (up) or falls
  // (low) without leaving the box.
  auto in_up = [&](std::int64_t t) {
    return at(sign, t) > 0 ? at(alpha, t) < c : at(alpha, t) > 0;
  };
  auto in_low = [&](std::int64_t t) {
    return at(sign, t) > 0 ? at(alpha, t) > 0 : at(alpha, t) < c;
  };

  iterations_ = 0;
  while (true) {
    // At the optimum, -y_t G_t over the up set is at most its minimum over
    // the low set; i is the worst violator from above.
    std::int64_t i = -1;
    double up_max = -std::numeric_limits<double>::infinity();
    for (std::int64_t t = 0; t < n; ++t) {
      if (in_up(t) && -at(sign, t) * at(gradient, t) > up_max) {
        up_max = -at(sign, t) * at(gradient, t);
        i = t;
      }
    }
    // j maximises the decrease b^2 / (2 a) of the objective from the step
    // along i, j, where b is the violation and a the curvature.
    std::int64_t j = -1;
    double low_min = std::numeric_limits<double>::infinity();
    double best_decrease = -std::numeric_limits<double>::infinity();
    for (std::int64_t t = 0; t < n; ++t) {
      if (!in_low(t)) continue;
      const double value = -at(sign, t) * at(gradient, t);
      low_min = std::min(low_min, value);
      const double violation = up_max - value;
      if (i < 0 || violation <= 0) continue;
      double curvature = kernel(i, i) + kernel(t, t) - 2 * kernel(i, t);
      if (curvature <= 0) curvature = kMinCurvature;
      const double decrease = violation * violation / curvature;
      if (decrease > best_decrease) {
        best_decrease = decrease;
        j = t;
      }
    }
    if (i < 0 || j < 0 || up_max - low_min < options_.tolerance) break;
    if (iterations_ == options_.max_iterations) {
      return InternalError("SMO did not converge in " + std::to_string(options_.max_iterations) +
                           " iterations");
    }
    ++iterations_;

    // alpha_i += y_i s and alpha_j -= y_j s keeps sum alpha y fixed; along s
    // the objective is a parabola with slope -violation and curvature a at
    // s = 0, so the step is violation / a, cut short at the box.
    double curvature = kernel(i, i) + kernel(j, j) - 2 * kernel(i, j);
    if (curvature <= 0) curvature = kMinCurvature;
    double step = (up_max + at(sign, j) * at(gradient, j)) / curvature;
    step = std::min(step, at(sign, i) > 0 ? c - at(alpha, i) : at(alpha, i));
    step = std::min(step, at(sign, j) > 0 ? at(alpha, j) : c - at(alpha, j));
    at(alpha, i) += at(sign, i) * step;
    at(alpha, j) -= at(sign, j) * step;
    // Snap to the bounds so that set membership is exact.
    for (const std::int64_t t : {i, j}) {
      if (at(alpha, t) < 1e-12 * c) at(alpha, t) = 0;
      if (at(alpha, t) > c * (1 - 1e-12)) at(alpha, t) = c;
    }
    for (std::int64_t t = 0; t < n; ++t) {
      at(gradient, t) += at(sign, t) * step * (kernel(t, i) - kernel(t, j));
    }
  }

  // The bias makes y_t f(x_t) = 1 on the free support vectors, averaged over
  // them; with none free, it is the midpoint of the interval the bounded
  // ones allow.
  double free_sum = 0;
  std::int64_t free_count = 0;
  double upper = std::numeric_limits<double>::infinity();
  double lower = -std::numeric_limits<double>::infinity();
  for (std::int64_t t = 0; t < n; ++t) {
    const double value = at(sign, t) * at(gradient, t);
    const bool at_upper = at(alpha, t) >= c;
    const bool at_lower = at(alpha, t) <= 0;
    if (!at_upper && !at_lower) {
      free_sum += value;
      ++free_count;
    } else if ((at_upper && at(sign, t) < 0) || (at_lower && at(sign, t) > 0)) {
      upper = std::min(upper, value);
    } else {
      lower = std::max(lower, value);
    }
  }
  const double rho =
      free_count > 0 ? free_sum / static_cast<double>(free_count) : (upper + lower) / 2;
  intercept_ = -rho;

  support_.clear();
  for (std::int64_t t = 0; t < n; ++t) {
    if (at(alpha, t) > 0) support_.push_back(t);
  }
  const auto m = static_cast<std::int64_t>(support_.size());
  vectors_ = linalg::Matrix(m, num_features_);
  coefficients_.assign(static_cast<std::size_t>(m), 0.0);
  for (std::int64_t s = 0; s < m; ++s) {
    const std::int64_t t = support_[static_cast<std::size_t>(s)];
    for (std::int64_t k = 0; k < num_features_; ++k) vectors_(s, k) = features(t, k);
    coefficients_[static_cast<std::size_t>(s)] = at(alpha, t) * at(sign, t);
  }
  support_vectors_ = vectors_.ToTensor();
  dual_coef_ = internal::VectorTensor(coefficients_);
  return OkStatus();
}

Tensor SupportVectorClassifier::DecisionFunction(const Tensor& x) const {
  RML_CHECK(num_features_ > 0, "SupportVectorClassifier is not fitted");
  const linalg::Matrix features = internal::Features(x, num_features_);
  std::vector<double> scores(static_cast<std::size_t>(features.rows()), intercept_);
  for (std::int64_t i = 0; i < features.rows(); ++i) {
    for (std::int64_t s = 0; s < vectors_.rows(); ++s) {
      scores[static_cast<std::size_t>(i)] +=
          coefficients_[static_cast<std::size_t>(s)] *
          KernelValue(vectors_.data() + s * num_features_, features.data() + i * num_features_);
    }
  }
  return internal::VectorTensor(scores);
}

Tensor SupportVectorClassifier::Predict(const Tensor& x) const {
  const Tensor scores = DecisionFunction(x);
  std::vector<std::int32_t> labels(static_cast<std::size_t>(scores.dim(0)));
  for (std::int64_t i = 0; i < scores.dim(0); ++i) {
    labels[static_cast<std::size_t>(i)] = scores.data<float>()[i] > 0 ? 1 : 0;
  }
  return internal::LabelTensor(labels);
}

}  // namespace rml::classical

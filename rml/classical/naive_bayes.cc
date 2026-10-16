#include "rml/classical/naive_bayes.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

#include "rml/classical/common.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::classical {
namespace {

// Class counts, failing when some class in 0..K-1 has no rows.
Expected<std::vector<std::int64_t>> ClassCounts(const std::vector<std::int32_t>& labels) {
  std::vector<std::int64_t> counts(static_cast<std::size_t>(internal::NumClasses(labels)));
  for (std::int32_t label : labels) ++counts[static_cast<std::size_t>(label)];
  for (std::int64_t c : counts) {
    if (c == 0) return InvalidArgumentError("every class in 0..max(y) needs at least one sample");
  }
  return counts;
}

// Normalizes each row of joint log-likelihoods into log posteriors.
Tensor NormalizeRows(const linalg::Matrix& joint) {
  const std::int64_t k = joint.cols();
  Tensor out = Tensor::Empty(Shape{joint.rows(), k});
  for (std::int64_t i = 0; i < joint.rows(); ++i) {
    double top = joint(i, 0);
    for (std::int64_t c = 1; c < k; ++c) top = std::max(top, joint(i, c));
    double total = 0;
    for (std::int64_t c = 0; c < k; ++c) total += std::exp(joint(i, c) - top);
    const double log_total = top + std::log(total);
    for (std::int64_t c = 0; c < k; ++c) {
      out.data<float>()[i * k + c] = static_cast<float>(joint(i, c) - log_total);
    }
  }
  return out;
}

Tensor ExpTensor(const Tensor& log_probs) {
  Tensor out = Tensor::Empty(log_probs.shape());
  for (std::int64_t i = 0; i < log_probs.numel(); ++i) {
    out.data<float>()[i] = std::exp(log_probs.data<float>()[i]);
  }
  return out;
}

}  // namespace

Status GaussianNb::Fit(const Tensor& x, const Tensor& y) {
  RML_CHECK(options_.var_smoothing >= 0, "var_smoothing must be non-negative");
  const linalg::Matrix data = internal::Features(x);
  const std::int64_t n = data.rows();
  const std::int64_t d = data.cols();
  const std::vector<std::int32_t> labels = internal::ClassLabels(y, n);
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> counts, ClassCounts(labels));
  const auto k = static_cast<std::int64_t>(counts.size());

  linalg::Matrix mean(k, d);
  linalg::Matrix var(k, d);
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = 0; j < d; ++j) mean(labels[static_cast<std::size_t>(i)], j) += data(i, j);
  }
  for (std::int64_t c = 0; c < k; ++c) {
    for (std::int64_t j = 0; j < d; ++j) {
      mean(c, j) /= static_cast<double>(counts[static_cast<std::size_t>(c)]);
    }
  }
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int32_t c = labels[static_cast<std::size_t>(i)];
    for (std::int64_t j = 0; j < d; ++j) {
      const double diff = data(i, j) - mean(c, j);
      var(c, j) += diff * diff;
    }
  }
  // The smoothing scales with the largest variance of any feature overall.
  double largest = 0;
  for (std::int64_t j = 0; j < d; ++j) {
    double m = 0;
    for (std::int64_t i = 0; i < n; ++i) m += data(i, j);
    m /= static_cast<double>(n);
    double v = 0;
    for (std::int64_t i = 0; i < n; ++i) v += (data(i, j) - m) * (data(i, j) - m);
    largest = std::max(largest, v / static_cast<double>(n));
  }
  const double epsilon = options_.var_smoothing * largest;
  std::vector<double> prior(static_cast<std::size_t>(k));
  for (std::int64_t c = 0; c < k; ++c) {
    const auto count = static_cast<double>(counts[static_cast<std::size_t>(c)]);
    prior[static_cast<std::size_t>(c)] = count / static_cast<double>(n);
    for (std::int64_t j = 0; j < d; ++j) var(c, j) = var(c, j) / count + epsilon;
  }
  class_prior_ = internal::VectorTensor(prior);
  means_ = mean.ToTensor();
  variances_ = var.ToTensor();
  return OkStatus();
}

Tensor GaussianNb::PredictLogProba(const Tensor& x) const {
  RML_CHECK(means_.defined(), "PredictLogProba called before Fit");
  const std::int64_t k = means_.dim(0);
  const std::int64_t d = means_.dim(1);
  const linalg::Matrix data = internal::Features(x, d);
  const float* mu = means_.data<float>();
  const float* var = variances_.data<float>();
  linalg::Matrix joint(data.rows(), k);
  for (std::int64_t i = 0; i < data.rows(); ++i) {
    for (std::int64_t c = 0; c < k; ++c) {
      double s = std::log(static_cast<double>(class_prior_.data<float>()[c]));
      for (std::int64_t j = 0; j < d; ++j) {
        const double v = var[c * d + j];
        const double diff = data(i, j) - mu[c * d + j];
        s -= 0.5 * (std::log(2 * std::numbers::pi * v) + diff * diff / v);
      }
      joint(i, c) = s;
    }
  }
  return NormalizeRows(joint);
}

Tensor GaussianNb::PredictProba(const Tensor& x) const { return ExpTensor(PredictLogProba(x)); }

Tensor GaussianNb::Predict(const Tensor& x) const {
  return internal::ArgMaxRows(linalg::Matrix::FromTensor(PredictLogProba(x)));
}

Status MultinomialNb::Fit(const Tensor& x, const Tensor& y) {
  RML_CHECK(options_.alpha >= 0, "alpha must be non-negative");
  const linalg::Matrix data = internal::Features(x);
  const std::int64_t n = data.rows();
  const std::int64_t d = data.cols();
  const std::vector<std::int32_t> labels = internal::ClassLabels(y, n);
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> counts, ClassCounts(labels));
  const auto k = static_cast<std::int64_t>(counts.size());

  linalg::Matrix feature_counts(k, d);
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = 0; j < d; ++j) {
      if (data(i, j) < 0) return InvalidArgumentError("multinomial features must be non-negative");
      feature_counts(labels[static_cast<std::size_t>(i)], j) += data(i, j);
    }
  }
  linalg::Matrix log_prob(k, d);
  std::vector<double> log_prior(static_cast<std::size_t>(k));
  for (std::int64_t c = 0; c < k; ++c) {
    double total = 0;
    for (std::int64_t j = 0; j < d; ++j) total += feature_counts(c, j) + options_.alpha;
    for (std::int64_t j = 0; j < d; ++j) {
      log_prob(c, j) = std::log(feature_counts(c, j) + options_.alpha) - std::log(total);
    }
    log_prior[static_cast<std::size_t>(c)] =
        std::log(static_cast<double>(counts[static_cast<std::size_t>(c)]) / static_cast<double>(n));
  }
  class_log_prior_ = internal::VectorTensor(log_prior);
  feature_log_prob_ = log_prob.ToTensor();
  return OkStatus();
}

Tensor MultinomialNb::PredictLogProba(const Tensor& x) const {
  RML_CHECK(feature_log_prob_.defined(), "PredictLogProba called before Fit");
  const std::int64_t k = feature_log_prob_.dim(0);
  const std::int64_t d = feature_log_prob_.dim(1);
  const linalg::Matrix data = internal::Features(x, d);
  const float* log_prob = feature_log_prob_.data<float>();
  linalg::Matrix joint(data.rows(), k);
  for (std::int64_t i = 0; i < data.rows(); ++i) {
    for (std::int64_t c = 0; c < k; ++c) {
      double s = class_log_prior_.data<float>()[c];
      for (std::int64_t j = 0; j < d; ++j) {
        // 0 * log(0) is 0 when alpha = 0 leaves a feature unseen.
        if (data(i, j) != 0) s += data(i, j) * log_prob[c * d + j];
      }
      joint(i, c) = s;
    }
  }
  return NormalizeRows(joint);
}

Tensor MultinomialNb::PredictProba(const Tensor& x) const { return ExpTensor(PredictLogProba(x)); }

Tensor MultinomialNb::Predict(const Tensor& x) const {
  return internal::ArgMaxRows(linalg::Matrix::FromTensor(PredictLogProba(x)));
}

}  // namespace rml::classical

#ifndef RML_CLASSICAL_NAIVE_BAYES_H_
#define RML_CLASSICAL_NAIVE_BAYES_H_

// Naive Bayes classifiers.
// https://rayaq.ca/ml-models/naive-bayes
//
// Bayes' rule gives p(y | x) proportional to p(y) p(x | y). The naive
// assumption is that features are independent given the class, so
// p(x | y) = prod_j p(x_j | y): each class needs only one small
// per-feature model, fitted by counting. Everything is computed in log space
// and normalized with log-sum-exp, since a product of many small
// probabilities underflows.
//
// GaussianNb models each feature as N(mean_cj, var_cj). A tiny multiple of
// the largest feature variance is added to every variance so a feature that
// is constant within a class does not divide by zero.
//
// MultinomialNb models count features (word counts, say): p(x | y = c) is a
// multinomial with per-feature probabilities theta_cj, estimated with
// additive (Laplace) smoothing alpha so an unseen feature does not zero out
// a class.

#include <cstdint>

#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::classical {

class GaussianNb {
 public:
  struct Options {
    double var_smoothing = 1e-9;
  };

  GaussianNb() = default;
  explicit GaussianNb(const Options& options) : options_(options) {}

  // x is f32 [n, d], y i32 [n]. Every class in 0..max(y) needs a sample.
  Status Fit(const Tensor& x, const Tensor& y);
  // f32 [m, K]: log p(y = k | x).
  Tensor PredictLogProba(const Tensor& x) const;
  Tensor PredictProba(const Tensor& x) const;
  Tensor Predict(const Tensor& x) const;

  const Tensor& class_prior() const { return class_prior_; }  // f32 [K]
  const Tensor& means() const { return means_; }              // f32 [K, d]
  const Tensor& variances() const { return variances_; }      // f32 [K, d], smoothed

 private:
  Options options_;
  Tensor class_prior_;
  Tensor means_;
  Tensor variances_;
};

class MultinomialNb {
 public:
  struct Options {
    double alpha = 1;
  };

  MultinomialNb() = default;
  explicit MultinomialNb(const Options& options) : options_(options) {}

  // x is f32 [n, d] of non-negative counts, y i32 [n]. Every class in
  // 0..max(y) needs a sample.
  Status Fit(const Tensor& x, const Tensor& y);
  Tensor PredictLogProba(const Tensor& x) const;
  Tensor PredictProba(const Tensor& x) const;
  Tensor Predict(const Tensor& x) const;

  const Tensor& class_log_prior() const { return class_log_prior_; }    // f32 [K]
  const Tensor& feature_log_prob() const { return feature_log_prob_; }  // f32 [K, d]

 private:
  Options options_;
  Tensor class_log_prior_;
  Tensor feature_log_prob_;
};

}  // namespace rml::classical

#endif  // RML_CLASSICAL_NAIVE_BAYES_H_

#ifndef RML_CLASSICAL_LOGISTIC_REGRESSION_H_
#define RML_CLASSICAL_LOGISTIC_REGRESSION_H_

// L2-regularized logistic regression, binary and multinomial.
// https://rayaq.ca/ml-models/logistic-regression
//
// With two classes the model is p(y = 1 | x) = sigmoid(x . w + b); with K > 2
// it is p(y = k | x) = softmax(x W^T + b)_k, one weight row per class. The
// fit minimizes the summed negative log-likelihood plus ||W||^2 / (2 C), the
// same objective (and so the same optimum) as scikit-learn's
// LogisticRegression; the intercept is not penalized.
//
// The objective is convex and smooth, so Newton's method converges in a
// handful of steps: each step solves H d = g for the full Hessian, where the
// Hessian of the loss in the logits is p (1 - p) (binary) or
// diag(p) - p p^T (softmax). A backtracking line search keeps every step
// downhill. The Hessian has (outputs * (d + 1))^2 entries, which suits the
// small-d problems this class is for.

#include <cstdint>

#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::classical {

class LogisticRegression {
 public:
  struct Options {
    // Inverse regularization strength; larger means a weaker penalty.
    double c = 1;
    bool fit_intercept = true;
    int max_iterations = 100;
    // Stop once the gradient's largest entry falls below this.
    double tolerance = 1e-8;
  };

  LogisticRegression() = default;
  explicit LogisticRegression(const Options& options) : options_(options) {}

  // x is f32 [n, d]; y is i32 [n] with labels 0..K-1, K >= 2. Fails when the
  // labels hold fewer than two classes or Newton does not converge.
  Status Fit(const Tensor& x, const Tensor& y);
  // f32 [n, K]; rows sum to 1.
  Tensor PredictProba(const Tensor& x) const;
  // i32 [n]: the most probable class.
  Tensor Predict(const Tensor& x) const;

  // f32 [1, d] for binary problems (the weights of class 1), [K, d] otherwise.
  const Tensor& coef() const { return coef_; }
  // f32 [1] or [K].
  const Tensor& intercept() const { return intercept_; }
  int num_classes() const { return num_classes_; }
  int iterations() const { return iterations_; }

 private:
  Options options_;
  Tensor coef_;
  Tensor intercept_;
  int num_classes_ = 0;
  int iterations_ = 0;
};

}  // namespace rml::classical

#endif  // RML_CLASSICAL_LOGISTIC_REGRESSION_H_

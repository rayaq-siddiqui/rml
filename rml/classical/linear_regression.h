#ifndef RML_CLASSICAL_LINEAR_REGRESSION_H_
#define RML_CLASSICAL_LINEAR_REGRESSION_H_

// Linear and ridge regression.
// https://rayaq.ca/ml-models/linear-regression
// https://rayaq.ca/ml-models/regularization
//
// The model is y ~ x . w + b. Ridge regression minimizes
//   ||y - X w - b||^2 + l2 ||w||^2,
// which is ordinary least squares when l2 = 0. The intercept is not
// penalized: centering X and y removes it, the weights solve the normal
// equations (Xc^T Xc + l2 I) w = Xc^T yc, and b = mean(y) - mean(x) . w.
// The l2 term makes the system positive definite, so ridge has a unique
// answer even when features are collinear.
//
// Gradient descent minimizes the same objective divided by n. It converges
// for learning rates below 2 / lambda_max(Xc^T Xc / n + l2 / n), so
// standardize features first; it exists to teach the iterative method that
// scales past what a d x d solve can handle.

#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::classical {

class LinearRegression {
 public:
  enum class Solver { kNormalEquations, kGradientDescent };

  struct Options {
    double l2 = 0;
    bool fit_intercept = true;
    Solver solver = Solver::kNormalEquations;
    // Gradient descent only.
    double learning_rate = 0.1;
    int max_iterations = 10000;
    // Stop once the gradient's largest entry falls below this.
    double tolerance = 1e-7;
  };

  LinearRegression() = default;
  explicit LinearRegression(const Options& options) : options_(options) {}

  // x is f32 [n, d], y f32 [n]. Fails when the normal equations are singular
  // (collinear features and l2 = 0) or gradient descent diverges.
  Status Fit(const Tensor& x, const Tensor& y);
  // f32 [n].
  Tensor Predict(const Tensor& x) const;

  const Tensor& coef() const { return coef_; }  // f32 [d]
  float intercept() const { return intercept_; }
  // Gradient-descent iterations used by the last Fit; 0 for normal equations.
  int iterations() const { return iterations_; }

 private:
  Options options_;
  Tensor coef_;
  float intercept_ = 0;
  int iterations_ = 0;
};

}  // namespace rml::classical

#endif  // RML_CLASSICAL_LINEAR_REGRESSION_H_

#include "rml/classical/linear_regression.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rml/classical/common.h"
#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/cholesky.h"
#include "rml/linalg/matrix.h"

namespace rml::classical {
namespace {

std::vector<double> SolveNormalEquations(const linalg::Matrix& xc, const linalg::Matrix& yc,
                                         double l2, Status& status) {
  linalg::Matrix gram = xc.Transposed() * xc;
  for (std::int64_t i = 0; i < gram.rows(); ++i) gram(i, i) += l2;
  Expected<linalg::Matrix> l = linalg::CholeskyFactor(gram);
  if (!l.has_value()) {
    status = InvalidArgumentError(
        "normal equations are singular (collinear features); set l2 > 0 for ridge regression");
    return {};
  }
  const linalg::Matrix w = linalg::CholeskySolve(*l, xc.Transposed() * yc);
  return {w.data(), w.data() + w.rows()};
}

std::vector<double> GradientDescent(const linalg::Matrix& xc, const linalg::Matrix& yc,
                                    const LinearRegression::Options& options, int& iterations,
                                    Status& status) {
  const std::int64_t n = xc.rows();
  const std::int64_t d = xc.cols();
  const auto inv_n = 1.0 / static_cast<double>(n);
  std::vector<double> w(static_cast<std::size_t>(d));
  std::vector<double> residual(static_cast<std::size_t>(n));
  std::vector<double> grad(static_cast<std::size_t>(d));
  for (iterations = 1; iterations <= options.max_iterations; ++iterations) {
    for (std::int64_t i = 0; i < n; ++i) {
      double pred = 0;
      for (std::int64_t j = 0; j < d; ++j) pred += xc(i, j) * w[static_cast<std::size_t>(j)];
      residual[static_cast<std::size_t>(i)] = pred - yc(i, 0);
    }
    double largest = 0;
    for (std::int64_t j = 0; j < d; ++j) {
      double g = options.l2 * w[static_cast<std::size_t>(j)];
      for (std::int64_t i = 0; i < n; ++i) g += xc(i, j) * residual[static_cast<std::size_t>(i)];
      grad[static_cast<std::size_t>(j)] = g * inv_n;
      largest = std::max(largest, std::abs(g * inv_n));
    }
    if (!std::isfinite(largest)) {
      status = InvalidArgumentError("gradient descent diverged; lower the learning rate");
      return {};
    }
    if (largest < options.tolerance) break;
    for (std::size_t j = 0; j < w.size(); ++j) w[j] -= options.learning_rate * grad[j];
  }
  return w;
}

}  // namespace

Status LinearRegression::Fit(const Tensor& x, const Tensor& y) {
  RML_CHECK(options_.l2 >= 0, "l2 must be non-negative");
  linalg::Matrix xc = internal::Features(x);
  const std::int64_t n = xc.rows();
  const std::int64_t d = xc.cols();
  const std::vector<double> targets = internal::Targets(y, n);

  std::vector<double> x_mean(static_cast<std::size_t>(d));
  double y_mean = 0;
  if (options_.fit_intercept) {
    for (std::int64_t i = 0; i < n; ++i) {
      for (std::int64_t j = 0; j < d; ++j) x_mean[static_cast<std::size_t>(j)] += xc(i, j);
      y_mean += targets[static_cast<std::size_t>(i)];
    }
    for (double& m : x_mean) m /= static_cast<double>(n);
    y_mean /= static_cast<double>(n);
  }
  linalg::Matrix yc(n, 1);
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = 0; j < d; ++j) xc(i, j) -= x_mean[static_cast<std::size_t>(j)];
    yc(i, 0) = targets[static_cast<std::size_t>(i)] - y_mean;
  }

  Status status;
  iterations_ = 0;
  const std::vector<double> w = options_.solver == Solver::kNormalEquations
                                    ? SolveNormalEquations(xc, yc, options_.l2, status)
                                    : GradientDescent(xc, yc, options_, iterations_, status);
  RML_RETURN_IF_ERROR(status);

  double b = y_mean;
  for (std::size_t j = 0; j < w.size(); ++j) b -= x_mean[j] * w[j];
  coef_ = internal::VectorTensor(w);
  intercept_ = static_cast<float>(b);
  return OkStatus();
}

Tensor LinearRegression::Predict(const Tensor& x) const {
  RML_CHECK(coef_.defined(), "Predict called before Fit");
  const linalg::Matrix m = internal::Features(x, coef_.dim(0));
  const float* w = coef_.data<float>();
  std::vector<double> pred(static_cast<std::size_t>(m.rows()), intercept_);
  for (std::int64_t i = 0; i < m.rows(); ++i) {
    for (std::int64_t j = 0; j < m.cols(); ++j) pred[static_cast<std::size_t>(i)] += m(i, j) * w[j];
  }
  return internal::VectorTensor(pred);
}

}  // namespace rml::classical

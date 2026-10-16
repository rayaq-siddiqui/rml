#include "rml/metrics/regression.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/tensor.h"
#include "rml/metrics/inputs.h"

namespace rml::metrics {
namespace {

using Pair = std::pair<std::vector<double>, std::vector<double>>;

Pair Inputs(const Tensor& y_true, const Tensor& y_pred) {
  RML_CHECK(y_true.shape() == y_pred.shape(), "y_true and y_pred differ in shape");
  RML_CHECK(y_true.numel() > 0, "regression metrics need at least one value");
  return {internal::ValueVector(y_true), internal::ValueVector(y_pred)};
}

double Mean(const std::vector<double>& v) {
  double sum = 0;
  for (double x : v) sum += x;
  return sum / static_cast<double>(v.size());
}

double Variance(const std::vector<double>& v) {
  const double mean = Mean(v);
  double sum = 0;
  for (double x : v) sum += (x - mean) * (x - mean);
  return sum / static_cast<double>(v.size());
}

// 1 - numerator / denominator, with scikit-learn's convention when the
// denominator is zero.
double OneMinusRatio(double numerator, double denominator) {
  if (denominator == 0) return numerator == 0 ? 1 : 0;
  return 1 - numerator / denominator;
}

}  // namespace

float MeanSquaredError(const Tensor& y_true, const Tensor& y_pred) {
  const auto [y, y_hat] = Inputs(y_true, y_pred);
  double sum = 0;
  for (std::size_t i = 0; i < y.size(); ++i) sum += (y[i] - y_hat[i]) * (y[i] - y_hat[i]);
  return static_cast<float>(sum / static_cast<double>(y.size()));
}

float RootMeanSquaredError(const Tensor& y_true, const Tensor& y_pred) {
  return std::sqrt(MeanSquaredError(y_true, y_pred));
}

float MeanAbsoluteError(const Tensor& y_true, const Tensor& y_pred) {
  const auto [y, y_hat] = Inputs(y_true, y_pred);
  double sum = 0;
  for (std::size_t i = 0; i < y.size(); ++i) sum += std::abs(y[i] - y_hat[i]);
  return static_cast<float>(sum / static_cast<double>(y.size()));
}

float MeanAbsolutePercentageError(const Tensor& y_true, const Tensor& y_pred) {
  const auto [y, y_hat] = Inputs(y_true, y_pred);
  const double eps = std::numeric_limits<double>::epsilon();
  double sum = 0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    sum += std::abs(y[i] - y_hat[i]) / std::max(std::abs(y[i]), eps);
  }
  return static_cast<float>(sum / static_cast<double>(y.size()));
}

float MedianAbsoluteError(const Tensor& y_true, const Tensor& y_pred) {
  const auto [y, y_hat] = Inputs(y_true, y_pred);
  std::vector<double> errors(y.size());
  for (std::size_t i = 0; i < y.size(); ++i) errors[i] = std::abs(y[i] - y_hat[i]);
  std::sort(errors.begin(), errors.end());
  const std::size_t mid = errors.size() / 2;
  const double median = errors.size() % 2 == 1 ? errors[mid] : (errors[mid - 1] + errors[mid]) / 2;
  return static_cast<float>(median);
}

float R2Score(const Tensor& y_true, const Tensor& y_pred) {
  const auto [y, y_hat] = Inputs(y_true, y_pred);
  const double mean = Mean(y);
  double ss_res = 0;
  double ss_tot = 0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    ss_res += (y[i] - y_hat[i]) * (y[i] - y_hat[i]);
    ss_tot += (y[i] - mean) * (y[i] - mean);
  }
  return static_cast<float>(OneMinusRatio(ss_res, ss_tot));
}

float ExplainedVariance(const Tensor& y_true, const Tensor& y_pred) {
  const auto [y, y_hat] = Inputs(y_true, y_pred);
  std::vector<double> residual(y.size());
  for (std::size_t i = 0; i < y.size(); ++i) residual[i] = y[i] - y_hat[i];
  return static_cast<float>(OneMinusRatio(Variance(residual), Variance(y)));
}

}  // namespace rml::metrics

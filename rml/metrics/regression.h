#ifndef RML_METRICS_REGRESSION_H_
#define RML_METRICS_REGRESSION_H_

// Metrics for real-valued predictions.
// https://rayaq.ca/ml-models/regression-metrics
//
// Inputs are f32 tensors of equal shape, compared element by element.
// Squared errors punish large misses heavily, absolute errors are robust to
// outliers, and R^2 = 1 - SS_res / SS_tot compares the model with always
// predicting the mean of y_true: 1 is perfect, 0 is no better than the mean,
// and it is negative when the model is worse.

#include "rml/core/tensor.h"

namespace rml::metrics {

float MeanSquaredError(const Tensor& y_true, const Tensor& y_pred);
float RootMeanSquaredError(const Tensor& y_true, const Tensor& y_pred);
float MeanAbsoluteError(const Tensor& y_true, const Tensor& y_pred);
// mean |y - y_hat| / max(|y|, eps), as a fraction rather than a percentage.
float MeanAbsolutePercentageError(const Tensor& y_true, const Tensor& y_pred);
float MedianAbsoluteError(const Tensor& y_true, const Tensor& y_pred);
// When y_true is constant, SS_tot is zero; like scikit-learn this returns 1
// for a perfect prediction and 0 otherwise.
float R2Score(const Tensor& y_true, const Tensor& y_pred);
// 1 - Var(y - y_hat) / Var(y): R^2 without penalizing a constant bias.
float ExplainedVariance(const Tensor& y_true, const Tensor& y_pred);

}  // namespace rml::metrics

#endif  // RML_METRICS_REGRESSION_H_

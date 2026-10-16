#ifndef RML_METRICS_RANKING_H_
#define RML_METRICS_RANKING_H_

// Threshold-free metrics for scores: ROC and precision-recall curves.
// https://rayaq.ca/ml-models/classification-metrics
//
// A binary classifier that outputs a score can be cut at any threshold t,
// predicting positive when score >= t. Sweeping t from high to low traces a
// curve. ROC plots the true positive rate against the false positive rate;
// its area is the probability that a random positive outranks a random
// negative (ties count half). The precision-recall curve suits rare positives
// better, because precision ignores the many easy negatives.
//
// Labels are rank-1 i32 tensors of 0 and 1; scores are rank-1 f32. Each curve
// has one point per distinct score, in decreasing threshold order, after a
// first point at threshold +infinity where nothing is predicted positive.

#include <vector>

#include "rml/core/tensor.h"

namespace rml::metrics {

struct Roc {
  std::vector<float> fpr;
  std::vector<float> tpr;
  std::vector<float> thresholds;
};
Roc RocCurve(const Tensor& y_true, const Tensor& scores);
// The area under the ROC curve by the trapezoid rule; NaN unless both classes
// are present.
float RocAuc(const Tensor& y_true, const Tensor& scores);

struct PrecisionRecall {
  std::vector<float> precision;
  std::vector<float> recall;
  std::vector<float> thresholds;
};
// The first point is (recall 0, precision 1).
PrecisionRecall PrecisionRecallCurve(const Tensor& y_true, const Tensor& scores);
// sum_n (R_n - R_{n-1}) P_n: the precision at each threshold weighted by the
// recall it adds. This step-wise area is scikit-learn's average_precision_score
// and does not interpolate, so it is not optimistic. NaN without positives.
float AveragePrecision(const Tensor& y_true, const Tensor& scores);
// The trapezoid-rule area under the precision-recall curve, PR-AUC. It can
// overstate performance by interpolating linearly between points; prefer
// AveragePrecision. NaN without positives.
float PrAuc(const Tensor& y_true, const Tensor& scores);

}  // namespace rml::metrics

#endif  // RML_METRICS_RANKING_H_

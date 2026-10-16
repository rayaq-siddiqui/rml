#ifndef RML_METRICS_CLASSIFICATION_H_
#define RML_METRICS_CLASSIFICATION_H_

// Metrics for hard class predictions.
// https://rayaq.ca/ml-models/classification-metrics
//
// Everything starts from the confusion matrix C, where C[i][j] counts examples
// of true class i predicted as class j. For class c:
//   precision = C[c][c] / sum_i C[i][c]   (of the predicted c, how many were c)
//   recall    = C[c][c] / sum_j C[c][j]   (of the true c, how many were found)
//   F_beta    = (1 + beta^2) P R / (beta^2 P + R)
// A ratio with a zero denominator is reported as 0, as scikit-learn does.
// Labels are rank-1 i32 tensors of class indices in [0, num_classes).

#include <cstdint>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::metrics {

// i32 [num_classes, num_classes]; rows are true classes, columns predictions.
Tensor ConfusionMatrix(const Tensor& y_true, const Tensor& y_pred, int num_classes);

// The fraction of predictions that match.
float Accuracy(const Tensor& y_true, const Tensor& y_pred);
// The mean of per-class recall, which is robust to class imbalance.
float BalancedAccuracy(const Tensor& y_true, const Tensor& y_pred, int num_classes);

struct ClassScores {
  float precision = 0;
  float recall = 0;
  float f1 = 0;
  std::int64_t support = 0;  // examples whose true class this is
};

// Precision, recall, F1 and support for every class of a confusion matrix.
std::vector<ClassScores> PerClassScores(const Tensor& confusion);

enum class Average {
  kBinary,    // the scores of `positive_class` alone
  kMicro,     // pool every class's counts, then score; equals accuracy
  kMacro,     // the unweighted mean of per-class scores
  kWeighted,  // the mean of per-class scores weighted by support
};

// Averaged precision, recall and F1. `support` is the total number of examples
// counted (only the positive class's for kBinary). Like scikit-learn, macro
// and weighted F1 average the per-class F1 values rather than taking the F1 of
// the averaged precision and recall.
ClassScores PrecisionRecallF1(const Tensor& y_true, const Tensor& y_pred, int num_classes,
                              Average average = Average::kMacro, int positive_class = 1);

// F_beta from a precision and recall: beta > 1 weights recall more.
float FBeta(float precision, float recall, float beta);

// Matthews correlation coefficient: +1 perfect, 0 chance, -1 inverse;
// its multiclass form is Gorodkin's R_K statistic.
float MatthewsCorrelation(const Tensor& y_true, const Tensor& y_pred, int num_classes);

}  // namespace rml::metrics

#endif  // RML_METRICS_CLASSIFICATION_H_

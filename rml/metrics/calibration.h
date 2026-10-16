#ifndef RML_METRICS_CALIBRATION_H_
#define RML_METRICS_CALIBRATION_H_

// Metrics for predicted probabilities: log loss, Brier score and calibration.
// https://rayaq.ca/ml-models/calibration
//
// A model is calibrated when its confidence matches its accuracy: of the
// predictions made with confidence 0.8, about 80% should be right. The
// reliability diagram groups predictions into equal-width confidence bins and
// compares each bin's mean confidence with its accuracy; the expected
// calibration error (Guo et al., 2017) is the gap averaged over bins,
// weighted by how many predictions fall in each.
//
// Labels are rank-1 i32 class indices. `probs` is either rank 1, holding the
// probability of class 1 for binary labels, or [n, num_classes] rows of class
// probabilities.

#include <cstdint>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::metrics {

// The mean of -log p(true class), with probabilities clipped to [eps, 1 - eps]
// so a confident mistake costs a large but finite amount.
float LogLoss(const Tensor& y_true, const Tensor& probs, double eps = 1e-15);

// The mean squared distance between the probability vector and the one-hot
// label. For rank-1 binary probabilities this is mean (p - y)^2, scikit-learn's
// brier_score_loss; for rows it sums over classes.
float BrierScore(const Tensor& y_true, const Tensor& probs);

struct ReliabilityBin {
  float lower = 0;  // confidences in (lower, upper]; the first bin includes 0
  float upper = 0;
  float confidence = 0;  // mean confidence, 0 when empty
  float accuracy = 0;    // fraction correct, 0 when empty
  std::int64_t count = 0;
};

// Top-label reliability: each prediction is its most likely class, with that
// class's probability as the confidence. Rank-1 binary probabilities count as
// rows [1 - p, p].
std::vector<ReliabilityBin> ReliabilityDiagram(const Tensor& y_true, const Tensor& probs,
                                               int num_bins = 15);

// sum_b (n_b / n) |accuracy_b - confidence_b| over the reliability bins.
float ExpectedCalibrationError(const Tensor& y_true, const Tensor& probs, int num_bins = 15);

}  // namespace rml::metrics

#endif  // RML_METRICS_CALIBRATION_H_

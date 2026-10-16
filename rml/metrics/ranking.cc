#include "rml/metrics/ranking.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/tensor.h"
#include "rml/metrics/inputs.h"

namespace rml::metrics {
namespace {

// Cumulative true and false positive counts after each distinct threshold,
// from the highest score down.
struct Sweep {
  std::vector<double> tp;
  std::vector<double> fp;
  std::vector<float> thresholds;
};

Sweep SweepThresholds(const Tensor& y_true, const Tensor& scores) {
  const std::vector<bool> labels = internal::BinaryLabelVector(y_true);
  RML_CHECK(scores.rank() == 1, "scores must be rank 1");
  const std::vector<double> values = internal::ValueVector(scores);
  RML_CHECK(labels.size() == values.size(), "labels and scores differ in length");
  std::vector<std::size_t> order(values.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return values[a] > values[b]; });

  Sweep sweep;
  sweep.tp.push_back(0);
  sweep.fp.push_back(0);
  sweep.thresholds.push_back(std::numeric_limits<float>::infinity());
  double tp = 0;
  double fp = 0;
  for (std::size_t i = 0; i < order.size(); ++i) {
    if (labels[order[i]]) {
      ++tp;
    } else {
      ++fp;
    }
    // Tied scores move together, so emit a point only after the last of them.
    const bool last_of_tie = i + 1 == order.size() || values[order[i + 1]] != values[order[i]];
    if (last_of_tie) {
      sweep.tp.push_back(tp);
      sweep.fp.push_back(fp);
      sweep.thresholds.push_back(static_cast<float>(values[order[i]]));
    }
  }
  return sweep;
}

double Trapezoid(const std::vector<float>& x, const std::vector<float>& y) {
  double area = 0;
  for (std::size_t i = 1; i < x.size(); ++i) {
    area += (static_cast<double>(x[i]) - x[i - 1]) * (static_cast<double>(y[i]) + y[i - 1]) / 2;
  }
  return area;
}

}  // namespace

Roc RocCurve(const Tensor& y_true, const Tensor& scores) {
  const Sweep sweep = SweepThresholds(y_true, scores);
  const double positives = sweep.tp.back();
  const double negatives = sweep.fp.back();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  Roc roc;
  roc.thresholds = sweep.thresholds;
  for (std::size_t i = 0; i < sweep.tp.size(); ++i) {
    roc.tpr.push_back(static_cast<float>(positives > 0 ? sweep.tp[i] / positives : nan));
    roc.fpr.push_back(static_cast<float>(negatives > 0 ? sweep.fp[i] / negatives : nan));
  }
  return roc;
}

float RocAuc(const Tensor& y_true, const Tensor& scores) {
  const Roc roc = RocCurve(y_true, scores);
  if (std::isnan(roc.tpr.back()) || std::isnan(roc.fpr.back())) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  return static_cast<float>(Trapezoid(roc.fpr, roc.tpr));
}

PrecisionRecall PrecisionRecallCurve(const Tensor& y_true, const Tensor& scores) {
  const Sweep sweep = SweepThresholds(y_true, scores);
  const double positives = sweep.tp.back();
  PrecisionRecall pr;
  pr.thresholds = sweep.thresholds;
  pr.precision.push_back(1);
  pr.recall.push_back(positives > 0 ? 0.0f : std::numeric_limits<float>::quiet_NaN());
  for (std::size_t i = 1; i < sweep.tp.size(); ++i) {
    pr.precision.push_back(static_cast<float>(sweep.tp[i] / (sweep.tp[i] + sweep.fp[i])));
    pr.recall.push_back(static_cast<float>(sweep.tp[i] / positives));
  }
  return pr;
}

float AveragePrecision(const Tensor& y_true, const Tensor& scores) {
  const PrecisionRecall pr = PrecisionRecallCurve(y_true, scores);
  if (std::isnan(pr.recall.front())) return std::numeric_limits<float>::quiet_NaN();
  double area = 0;
  for (std::size_t i = 1; i < pr.recall.size(); ++i) {
    area += (static_cast<double>(pr.recall[i]) - pr.recall[i - 1]) * pr.precision[i];
  }
  return static_cast<float>(area);
}

float PrAuc(const Tensor& y_true, const Tensor& scores) {
  const PrecisionRecall pr = PrecisionRecallCurve(y_true, scores);
  if (std::isnan(pr.recall.front())) return std::numeric_limits<float>::quiet_NaN();
  return static_cast<float>(Trapezoid(pr.recall, pr.precision));
}

}  // namespace rml::metrics

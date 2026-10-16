#include "rml/metrics/calibration.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/tensor.h"
#include "rml/metrics/inputs.h"

namespace rml::metrics {
namespace {

// Labels with probability rows of equal width, expanding rank-1 binary input.
struct ProbabilityRows {
  std::vector<std::int32_t> labels;
  std::vector<double> probs;  // [n, num_classes] row-major
  std::size_t num_classes = 0;

  double At(std::size_t row, std::size_t cls) const { return probs[row * num_classes + cls]; }
};

ProbabilityRows Rows(const Tensor& y_true, const Tensor& probs) {
  ProbabilityRows rows;
  rows.labels = internal::LabelVector(y_true);
  const std::vector<double> values = internal::ValueVector(probs);
  RML_CHECK(probs.rank() == 1 || probs.rank() == 2, "probs must be rank 1 or 2");
  RML_CHECK(probs.dim(0) == static_cast<std::int64_t>(rows.labels.size()),
            "labels and probs differ in length");
  RML_CHECK(!rows.labels.empty(), "calibration metrics need at least one example");
  if (probs.rank() == 1) {
    rows.num_classes = 2;
    for (double p : values) {
      rows.probs.push_back(1 - p);
      rows.probs.push_back(p);
    }
  } else {
    rows.num_classes = static_cast<std::size_t>(probs.dim(1));
    rows.probs = values;
  }
  for (std::int32_t label : rows.labels) {
    RML_CHECK(label >= 0 && static_cast<std::size_t>(label) < rows.num_classes,
              "label out of range");
  }
  return rows;
}

}  // namespace

float LogLoss(const Tensor& y_true, const Tensor& probs, double eps) {
  const ProbabilityRows rows = Rows(y_true, probs);
  double total = 0;
  for (std::size_t i = 0; i < rows.labels.size(); ++i) {
    const double p = std::clamp(rows.At(i, static_cast<std::size_t>(rows.labels[i])), eps, 1 - eps);
    total -= std::log(p);
  }
  return static_cast<float>(total / static_cast<double>(rows.labels.size()));
}

float BrierScore(const Tensor& y_true, const Tensor& probs) {
  const ProbabilityRows rows = Rows(y_true, probs);
  double total = 0;
  for (std::size_t i = 0; i < rows.labels.size(); ++i) {
    for (std::size_t c = 0; c < rows.num_classes; ++c) {
      const double target = static_cast<std::size_t>(rows.labels[i]) == c ? 1 : 0;
      const double diff = rows.At(i, c) - target;
      total += diff * diff;
    }
  }
  // Rank-1 input expands to two columns, which counts each error twice.
  if (probs.rank() == 1) total /= 2;
  return static_cast<float>(total / static_cast<double>(rows.labels.size()));
}

std::vector<ReliabilityBin> ReliabilityDiagram(const Tensor& y_true, const Tensor& probs,
                                               int num_bins) {
  RML_CHECK(num_bins > 0, "num_bins must be positive");
  const ProbabilityRows rows = Rows(y_true, probs);
  const auto bins = static_cast<std::size_t>(num_bins);
  std::vector<double> confidence_sum(bins);
  std::vector<double> correct(bins);
  std::vector<std::int64_t> count(bins);
  for (std::size_t i = 0; i < rows.labels.size(); ++i) {
    std::size_t predicted = 0;
    for (std::size_t c = 1; c < rows.num_classes; ++c) {
      if (rows.At(i, c) > rows.At(i, predicted)) predicted = c;
    }
    const double confidence = rows.At(i, predicted);
    // Bin b covers (b / B, (b + 1) / B].
    const double scaled = std::ceil(confidence * num_bins) - 1;
    const auto b = static_cast<std::size_t>(std::clamp(scaled, 0.0, num_bins - 1.0));
    confidence_sum[b] += confidence;
    correct[b] += predicted == static_cast<std::size_t>(rows.labels[i]) ? 1 : 0;
    ++count[b];
  }
  std::vector<ReliabilityBin> result(bins);
  for (std::size_t b = 0; b < bins; ++b) {
    ReliabilityBin& bin = result[b];
    bin.lower = static_cast<float>(static_cast<double>(b) / num_bins);
    bin.upper = static_cast<float>(static_cast<double>(b + 1) / num_bins);
    bin.count = count[b];
    if (count[b] > 0) {
      const auto n = static_cast<double>(count[b]);
      bin.confidence = static_cast<float>(confidence_sum[b] / n);
      bin.accuracy = static_cast<float>(correct[b] / n);
    }
  }
  return result;
}

float ExpectedCalibrationError(const Tensor& y_true, const Tensor& probs, int num_bins) {
  const std::vector<ReliabilityBin> bins = ReliabilityDiagram(y_true, probs, num_bins);
  const auto n = static_cast<double>(y_true.dim(0));
  double ece = 0;
  for (const ReliabilityBin& bin : bins) {
    ece += static_cast<double>(bin.count) / n *
           std::abs(static_cast<double>(bin.accuracy) - bin.confidence);
  }
  return static_cast<float>(ece);
}

}  // namespace rml::metrics

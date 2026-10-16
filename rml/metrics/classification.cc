#include "rml/metrics/classification.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/metrics/inputs.h"

namespace rml::metrics {
namespace {

double SafeRatio(double numerator, double denominator) {
  return denominator == 0 ? 0 : numerator / denominator;
}

// The confusion matrix as int64 counts, row-major.
std::vector<std::int64_t> Counts(const Tensor& confusion, int& num_classes) {
  RML_CHECK(confusion.dtype() == DType::kI32 && confusion.rank() == 2 &&
                confusion.dim(0) == confusion.dim(1),
            "confusion matrix must be a square i32 matrix");
  num_classes = static_cast<int>(confusion.dim(0));
  const Tensor c = confusion.Contiguous();
  const std::int32_t* p = c.data<std::int32_t>();
  return {p, p + c.numel()};
}

}  // namespace

Tensor ConfusionMatrix(const Tensor& y_true, const Tensor& y_pred, int num_classes) {
  RML_CHECK(num_classes > 0, "num_classes must be positive");
  const std::vector<std::int32_t> truth = internal::LabelVector(y_true);
  const std::vector<std::int32_t> pred = internal::LabelVector(y_pred);
  RML_CHECK(truth.size() == pred.size(), "y_true and y_pred differ in length");
  Tensor result = Tensor::Zeros(Shape{num_classes, num_classes}, DType::kI32);
  std::int32_t* counts = result.data<std::int32_t>();
  for (std::size_t i = 0; i < truth.size(); ++i) {
    RML_CHECK(truth[i] >= 0 && truth[i] < num_classes && pred[i] >= 0 && pred[i] < num_classes,
              "label out of range");
    ++counts[truth[i] * num_classes + pred[i]];
  }
  return result;
}

float Accuracy(const Tensor& y_true, const Tensor& y_pred) {
  const std::vector<std::int32_t> truth = internal::LabelVector(y_true);
  const std::vector<std::int32_t> pred = internal::LabelVector(y_pred);
  RML_CHECK(truth.size() == pred.size(), "y_true and y_pred differ in length");
  RML_CHECK(!truth.empty(), "Accuracy needs at least one example");
  std::int64_t correct = 0;
  for (std::size_t i = 0; i < truth.size(); ++i) correct += truth[i] == pred[i];
  return static_cast<float>(static_cast<double>(correct) / static_cast<double>(truth.size()));
}

float BalancedAccuracy(const Tensor& y_true, const Tensor& y_pred, int num_classes) {
  double sum = 0;
  int present = 0;
  for (const ClassScores& s : PerClassScores(ConfusionMatrix(y_true, y_pred, num_classes))) {
    if (s.support == 0) continue;
    sum += s.recall;
    ++present;
  }
  return present == 0 ? 0.0f : static_cast<float>(sum / present);
}

std::vector<ClassScores> PerClassScores(const Tensor& confusion) {
  int k = 0;
  const std::vector<std::int64_t> counts = Counts(confusion, k);
  std::vector<ClassScores> scores(static_cast<std::size_t>(k));
  for (int c = 0; c < k; ++c) {
    std::int64_t predicted = 0;
    std::int64_t actual = 0;
    for (int i = 0; i < k; ++i) {
      predicted += counts[static_cast<std::size_t>(i * k + c)];
      actual += counts[static_cast<std::size_t>(c * k + i)];
    }
    const auto hits = static_cast<double>(counts[static_cast<std::size_t>(c * k + c)]);
    ClassScores& s = scores[static_cast<std::size_t>(c)];
    s.precision = static_cast<float>(SafeRatio(hits, static_cast<double>(predicted)));
    s.recall = static_cast<float>(SafeRatio(hits, static_cast<double>(actual)));
    s.f1 = FBeta(s.precision, s.recall, 1);
    s.support = actual;
  }
  return scores;
}

ClassScores PrecisionRecallF1(const Tensor& y_true, const Tensor& y_pred, int num_classes,
                              Average average, int positive_class) {
  const std::vector<ClassScores> per_class =
      PerClassScores(ConfusionMatrix(y_true, y_pred, num_classes));
  if (average == Average::kBinary) {
    RML_CHECK(positive_class >= 0 && positive_class < num_classes, "positive_class out of range");
    return per_class[static_cast<std::size_t>(positive_class)];
  }
  ClassScores result;
  for (const ClassScores& s : per_class) result.support += s.support;
  if (average == Average::kMicro) {
    // Every false positive for one class is a false negative for another, so
    // pooled precision and recall both equal accuracy.
    const float accuracy = Accuracy(y_true, y_pred);
    return {accuracy, accuracy, accuracy, result.support};
  }
  double precision = 0;
  double recall = 0;
  double f1 = 0;
  double total_weight = 0;
  for (const ClassScores& s : per_class) {
    const double weight = average == Average::kMacro ? 1.0 : static_cast<double>(s.support);
    precision += weight * s.precision;
    recall += weight * s.recall;
    f1 += weight * s.f1;
    total_weight += weight;
  }
  result.precision = static_cast<float>(SafeRatio(precision, total_weight));
  result.recall = static_cast<float>(SafeRatio(recall, total_weight));
  result.f1 = static_cast<float>(SafeRatio(f1, total_weight));
  return result;
}

float FBeta(float precision, float recall, float beta) {
  const double b2 = static_cast<double>(beta) * beta;
  return static_cast<float>(
      SafeRatio((1 + b2) * precision * recall, b2 * precision + static_cast<double>(recall)));
}

float MatthewsCorrelation(const Tensor& y_true, const Tensor& y_pred, int num_classes) {
  int k = 0;
  const std::vector<std::int64_t> counts = Counts(ConfusionMatrix(y_true, y_pred, num_classes), k);
  // R_K = (c s - sum_k t_k p_k) / sqrt((s^2 - sum t_k^2)(s^2 - sum p_k^2)), with
  // t_k true counts, p_k predicted counts, c correct and s the total.
  std::vector<double> t(static_cast<std::size_t>(k));
  std::vector<double> p(static_cast<std::size_t>(k));
  double correct = 0;
  double total = 0;
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j < k; ++j) {
      const auto n = static_cast<double>(counts[static_cast<std::size_t>(i * k + j)]);
      t[static_cast<std::size_t>(i)] += n;
      p[static_cast<std::size_t>(j)] += n;
      total += n;
      if (i == j) correct += n;
    }
  }
  double tp = 0;
  double tt = 0;
  double pp = 0;
  for (std::size_t i = 0; i < t.size(); ++i) {
    tp += t[i] * p[i];
    tt += t[i] * t[i];
    pp += p[i] * p[i];
  }
  const double denominator = std::sqrt((total * total - tt) * (total * total - pp));
  return static_cast<float>(SafeRatio(correct * total - tp, denominator));
}

}  // namespace rml::metrics

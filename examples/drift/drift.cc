#include "examples/drift/drift.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "rml/core/check.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

constexpr double kPsiAlarm = 0.1;
constexpr double kKsFamilyLevel = 0.01;
constexpr double kAccuracyStandardErrors = 3;

double Sigmoid(double z) { return 1 / (1 + std::exp(-z)); }

// The label rule: weights on the features, then the bias.
std::vector<double> TrueWeights(int features, bool after_concept_drift) {
  std::vector<double> w(static_cast<std::size_t>(features) + 1, 0.0);
  const double before[] = {1.5, -1.0, 0.5};
  const double after[] = {1.5, 1.0, -0.5};
  for (int f = 0; f < std::min(features, 3); ++f) {
    w[static_cast<std::size_t>(f)] = after_concept_drift ? after[f] : before[f];
  }
  return w;
}

double Logit(const std::vector<double>& w, const Batch& batch, std::size_t i) {
  double z = w.back();
  for (std::size_t f = 0; f < batch.x.size(); ++f) z += w[f] * batch.x[f][i];
  return z;
}

// Logistic regression by full-batch gradient descent; the loss is convex
// and the inputs standardized, so a fixed step converges.
std::vector<double> FitLogistic(const Batch& batch) {
  const std::size_t d = batch.x.size();
  const std::size_t n = batch.y.size();
  std::vector<double> w(d + 1, 0.0), gradient(d + 1);
  for (int step = 0; step < 500; ++step) {
    std::fill(gradient.begin(), gradient.end(), 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      const double residual = Sigmoid(Logit(w, batch, i)) - batch.y[i];
      for (std::size_t f = 0; f < d; ++f) gradient[f] += residual * batch.x[f][i];
      gradient[d] += residual;
    }
    for (std::size_t f = 0; f <= d; ++f) w[f] -= 1.0 * gradient[f] / static_cast<double>(n);
  }
  return w;
}

std::vector<double> Scores(const std::vector<double>& w, const Batch& batch) {
  std::vector<double> scores(batch.y.size());
  for (std::size_t i = 0; i < scores.size(); ++i) scores[i] = Sigmoid(Logit(w, batch, i));
  return scores;
}

double Accuracy(const std::vector<double>& scores, const std::vector<int>& y) {
  std::int64_t correct = 0;
  for (std::size_t i = 0; i < y.size(); ++i) correct += (scores[i] > 0.5) == (y[i] == 1);
  return static_cast<double>(correct) / static_cast<double>(y.size());
}

void Record(DetectorReport& report, int day, bool alarm) {
  if (!alarm) return;
  ++report.alarms;
  if (report.first_alarm < 0) report.first_alarm = day;
}

}  // namespace

double PopulationStabilityIndex(const std::vector<double>& reference,
                                const std::vector<double>& current, int bins) {
  RML_CHECK(!reference.empty() && !current.empty() && bins > 1, "need samples and bins");
  std::vector<double> sorted = reference;
  std::sort(sorted.begin(), sorted.end());
  std::vector<double> edges;
  for (int b = 1; b < bins; ++b) {
    edges.push_back(
        sorted[sorted.size() * static_cast<std::size_t>(b) / static_cast<std::size_t>(bins)]);
  }
  const auto histogram = [&](const std::vector<double>& values) {
    std::vector<double> mass(static_cast<std::size_t>(bins), 0.0);
    for (const double v : values) {
      mass[static_cast<std::size_t>(std::upper_bound(edges.begin(), edges.end(), v) -
                                    edges.begin())] += 1.0 / static_cast<double>(values.size());
    }
    for (double& m : mass) m = std::max(m, 1e-4);
    return mass;
  };
  const std::vector<double> p = histogram(current);
  const std::vector<double> q = histogram(reference);
  double psi = 0;
  for (std::size_t b = 0; b < p.size(); ++b) psi += (p[b] - q[b]) * std::log(p[b] / q[b]);
  return psi;
}

double KolmogorovSmirnov(std::vector<double> a, std::vector<double> b) {
  RML_CHECK(!a.empty() && !b.empty(), "need two samples");
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  const auto n = static_cast<double>(a.size());
  const auto m = static_cast<double>(b.size());
  std::size_t i = 0, j = 0;
  double largest = 0;
  while (i < a.size() && j < b.size()) {
    const double x = std::min(a[i], b[j]);
    while (i < a.size() && a[i] == x) ++i;
    while (j < b.size() && b[j] == x) ++j;
    largest = std::max(largest, std::abs(static_cast<double>(i) / n - static_cast<double>(j) / m));
  }
  return largest;
}

double KolmogorovSmirnovCriticalValue(std::int64_t n, std::int64_t m, double alpha) {
  RML_CHECK(n > 0 && m > 0 && alpha > 0 && alpha < 1, "need samples and a level in (0, 1)");
  const auto nn = static_cast<double>(n);
  const auto mm = static_cast<double>(m);
  return std::sqrt(-std::log(alpha / 2) / 2) * std::sqrt((nn + mm) / (nn * mm));
}

Batch MakeBatch(const StreamOptions& options, DriftKind kind, int day, std::int64_t n) {
  RML_CHECK(options.features >= 1 && n > 0, "need features and examples");
  // Days share inputs across the three streams, so they differ only by drift.
  random::Generator gen(options.seed * 100'003 + static_cast<std::uint64_t>(day + 2),
                        /*stream=*/61);
  const double shift = kind == DriftKind::kCovariate && day >= options.covariate_start
                           ? options.covariate_rate * (day - options.covariate_start + 1)
                           : 0;
  const std::vector<double> w =
      TrueWeights(options.features, kind == DriftKind::kConcept && day >= options.concept_day);
  Batch batch;
  batch.x.assign(static_cast<std::size_t>(options.features),
                 std::vector<double>(static_cast<std::size_t>(n)));
  batch.y.resize(static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < batch.y.size(); ++i) {
    for (auto& column : batch.x) column[i] = gen.NextNormal();
    batch.x[0][i] += shift;
    batch.y[i] = gen.NextDouble() < Sigmoid(Logit(w, batch, i)) ? 1 : 0;
  }
  return batch;
}

ScenarioReport MonitorStream(const StreamOptions& options, DriftKind kind) {
  const Batch reference = MakeBatch(options, kind, -1, options.reference_size);
  const Batch held_out = MakeBatch(options, kind, -2, options.reference_size);
  const std::vector<double> model = FitLogistic(reference);
  const std::vector<double> reference_scores = Scores(model, reference);

  ScenarioReport report;
  report.reference_accuracy = Accuracy(Scores(model, held_out), held_out.y);
  const double p = report.reference_accuracy;
  const double accuracy_floor =
      p - kAccuracyStandardErrors * std::sqrt(p * (1 - p) / static_cast<double>(options.per_day));
  const double ks_critical = KolmogorovSmirnovCriticalValue(options.reference_size, options.per_day,
                                                            kKsFamilyLevel / options.features);

  DetectorReport feature_psi{.name = "feature PSI > 0.1"};
  DetectorReport ks{.name = "feature KS, 1% level"};
  DetectorReport score_psi{.name = "score PSI > 0.1"};
  DetectorReport accuracy{.name = "accuracy, labels 7 days late"};
  for (int day = 0; day < options.days; ++day) {
    const Batch batch = MakeBatch(options, kind, day, options.per_day);
    double worst_psi = 0, worst_ks = 0;
    for (std::size_t f = 0; f < batch.x.size(); ++f) {
      worst_psi = std::max(worst_psi, PopulationStabilityIndex(reference.x[f], batch.x[f]));
      worst_ks = std::max(worst_ks, KolmogorovSmirnov(reference.x[f], batch.x[f]));
    }
    Record(feature_psi, day, worst_psi > kPsiAlarm);
    Record(ks, day, worst_ks > ks_critical);
    const std::vector<double> scores = Scores(model, batch);
    Record(score_psi, day, PopulationStabilityIndex(reference_scores, scores) > kPsiAlarm);
    report.daily_accuracy.push_back(Accuracy(scores, batch.y));
    const int labelled_day = day - options.label_delay;
    if (labelled_day >= 0) {
      Record(accuracy, day,
             report.daily_accuracy[static_cast<std::size_t>(labelled_day)] < accuracy_floor);
    }
  }
  report.detectors = {feature_psi, ks, score_psi, accuracy};
  return report;
}

}  // namespace rml::examples

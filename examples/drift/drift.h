#ifndef EXAMPLES_DRIFT_DRIFT_H_
#define EXAMPLES_DRIFT_DRIFT_H_

// Monitoring and drift: watching a deployed classifier's inputs, scores and
// delayed labels for the day its world stops matching its training data.
// https://rayaq.ca/ml-models/monitoring-and-drift
//
// A logistic model is fit on a reference window, then scored on a stream
// of daily batches. Each day four detectors compare the batch with the
// reference:
//
// - the population stability index (PSI) of each feature, over ten bins at
//   the reference deciles: sum (p - q) ln(p / q), alarming above 0.1;
// - the two-sample Kolmogorov-Smirnov statistic of each feature, the
//   largest gap between the two empirical CDFs, alarming above its
//   critical value at a 1% family-wise level (Bonferroni over features);
// - the PSI of the model's own scores, which needs no labels and moves
//   only when a shift reaches the prediction;
// - accuracy, alarming 3 standard errors below the reference, which sees
//   any drift that hurts the model, but only once the labels arrive, a week late.
//
// Three streams test them: no drift, to count false alarms; covariate
// drift, where one feature's mean creeps up by 0.03 standard deviations a
// day from day 20 while the label rule stays the same; and concept drift,
// where from day 30 the label rule changes but the inputs do not, which
// only the accuracy monitor can see.
//
// RESULTS (seeds 0-3, 500 examples a day): with no drift no detector alarms
// except KS, on one day of 60 for two seeds. Under covariate drift KS
// alarms first, on days 22-24 (a shift of 0.1-0.15 sigma), feature PSI on
// days 28-31 and score PSI on days 29-32; accuracy never alarms, because
// the shift moves examples away from the decision boundary and accuracy
// rises from 76-78% to 81-84%. Under concept drift the inputs never change,
// so the input monitors stay silent while accuracy falls to 57-62%; the
// accuracy monitor alarms on day 37, as soon as day 30's labels arrive.

#include <cstdint>
#include <string>
#include <vector>

namespace rml::examples {

// The PSI of `current` against `reference` over `bins` bins whose edges
// are the reference quantiles. Empty bins count 1e-4 of the mass, so the
// logarithm stays finite.
double PopulationStabilityIndex(const std::vector<double>& reference,
                                const std::vector<double>& current, int bins = 10);

// The two-sample Kolmogorov-Smirnov statistic sup_x |F_a(x) - F_b(x)|.
double KolmogorovSmirnov(std::vector<double> a, std::vector<double> b);

// The asymptotic critical value of the two-sample statistic at level
// `alpha`: sqrt(-ln(alpha / 2) / 2) sqrt((n + m) / (n m)).
double KolmogorovSmirnovCriticalValue(std::int64_t n, std::int64_t m, double alpha);

enum class DriftKind { kNone, kCovariate, kConcept };

struct StreamOptions {
  int features = 4;
  std::int64_t reference_size = 5000;
  int days = 60;
  std::int64_t per_day = 500;
  int covariate_start = 20;
  double covariate_rate = 0.03;  // Standard deviations of feature 0 a day.
  int concept_day = 30;
  int label_delay = 7;
  std::uint64_t seed = 0;
};

// Column-major features (`x[f][i]`) and labels of one batch.
struct Batch {
  std::vector<std::vector<double>> x;
  std::vector<int> y;
};

// Draws a batch for `day` (-1 for the reference window) of `kind`'s stream.
Batch MakeBatch(const StreamOptions& options, DriftKind kind, int day, std::int64_t n);

struct DetectorReport {
  std::string name;
  int first_alarm = -1;  // Day of the first alarm, -1 if none.
  int alarms = 0;        // Days in alarm.
};

struct ScenarioReport {
  std::vector<DetectorReport> detectors;  // Feature PSI, KS, score PSI, accuracy.
  double reference_accuracy = 0;
  std::vector<double> daily_accuracy;  // Indexed by day; known `label_delay` late.
};

ScenarioReport MonitorStream(const StreamOptions& options, DriftKind kind);

}  // namespace rml::examples

#endif  // EXAMPLES_DRIFT_DRIFT_H_

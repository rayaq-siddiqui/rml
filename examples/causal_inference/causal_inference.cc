#include "examples/causal_inference/causal_inference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/linalg/cholesky.h"
#include "rml/linalg/matrix.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

double Sigmoid(double z) { return 1 / (1 + std::exp(-z)); }

// w0 + w[1:] . x for weights with the intercept first.
double Linear(const std::vector<double>& weights, const std::vector<double>& x) {
  return std::inner_product(x.begin(), x.end(), weights.begin() + 1, weights[0]);
}

// Solves (A + ridge I) w = b for the [1, x] design accumulated by `add`.
template <typename AddRows>
std::vector<double> SolveNormalEquations(std::int64_t d, double ridge, const AddRows& add) {
  linalg::Matrix a(d, d);
  linalg::Matrix b(d, 1);
  for (std::int64_t i = 0; i < d; ++i) a(i, i) = ridge;
  add(a, b);
  for (std::int64_t i = 0; i < d; ++i) {
    for (std::int64_t j = i + 1; j < d; ++j) a(i, j) = a(j, i);
  }
  Expected<linalg::Matrix> factor = linalg::CholeskyFactor(a);
  RML_CHECK(factor.has_value(), "the normal equations are singular");
  const linalg::Matrix solution = linalg::CholeskySolve(*factor, b);
  std::vector<double> w(static_cast<std::size_t>(d));
  for (std::int64_t i = 0; i < d; ++i) w[static_cast<std::size_t>(i)] = solution(i, 0);
  return w;
}

// Adds weight * [1, x] [1, x]^T to the lower triangle of a and
// weight * target * [1, x] to b.
void AddRow(const std::vector<double>& x, double weight, double target, linalg::Matrix& a,
            linalg::Matrix& b) {
  const auto d = static_cast<std::int64_t>(x.size()) + 1;
  const auto feature = [&](std::int64_t i) {
    return i == 0 ? 1.0 : x[static_cast<std::size_t>(i - 1)];
  };
  for (std::int64_t i = 0; i < d; ++i) {
    b(i, 0) += weight * target * feature(i);
    for (std::int64_t j = 0; j <= i; ++j) a(i, j) += weight * feature(i) * feature(j);
  }
}

std::vector<double> FitArm(const CausalSample& sample, int arm) {
  std::vector<std::vector<double>> x;
  std::vector<double> y;
  for (std::size_t i = 0; i < sample.t.size(); ++i) {
    if (sample.t[i] != arm) continue;
    x.push_back(sample.x[i]);
    y.push_back(sample.y[i]);
  }
  return FitLinear(x, y);
}

}  // namespace

CausalSample MakeCausalSample(const CausalDataOptions& options) {
  RML_CHECK(options.units > 0 && options.covariates >= 3, "need units and three covariates");
  random::Generator gen(options.seed, /*stream=*/54);
  CausalSample sample;
  for (std::int64_t u = 0; u < options.units; ++u) {
    std::vector<double> x(static_cast<std::size_t>(options.covariates));
    for (double& v : x) v = gen.NextNormal();
    const double propensity =
        options.randomized ? 0.5 : Sigmoid(options.confounding * x[0] + 0.5 * x[1] - 0.2);
    const int t = gen.NextDouble() < propensity ? 1 : 0;
    const double untreated = 1 + x[0] + options.nonlinearity * std::exp(x[0]) / 2 + 0.5 * x[2];
    const double effect = options.effect + x[1];
    sample.y.push_back(untreated + t * effect + options.noise * gen.NextNormal());
    sample.x.push_back(std::move(x));
    sample.t.push_back(t);
    sample.true_propensity.push_back(propensity);
  }
  return sample;
}

std::vector<double> FitLinear(const std::vector<std::vector<double>>& x,
                              const std::vector<double>& y) {
  RML_CHECK(!x.empty() && x.size() == y.size(), "need as many outcomes as rows");
  const auto d = static_cast<std::int64_t>(x.front().size()) + 1;
  return SolveNormalEquations(d, 1e-9, [&](linalg::Matrix& a, linalg::Matrix& b) {
    for (std::size_t i = 0; i < x.size(); ++i) AddRow(x[i], 1, y[i], a, b);
  });
}

std::vector<double> FitLogistic(const std::vector<std::vector<double>>& x,
                                const std::vector<int>& t) {
  RML_CHECK(!x.empty() && x.size() == t.size(), "need as many treatments as rows");
  const auto d = static_cast<std::int64_t>(x.front().size()) + 1;
  std::vector<double> w(static_cast<std::size_t>(d), 0.0);
  // Newton's method as iteratively reweighted least squares: each step
  // regresses the working response z = logit + (t - p) / (p (1 - p)) on x
  // with weights p (1 - p).
  constexpr int kNewtonSteps = 25;
  for (int step = 0; step < kNewtonSteps; ++step) {
    w = SolveNormalEquations(d, 1e-9, [&](linalg::Matrix& a, linalg::Matrix& b) {
      for (std::size_t i = 0; i < x.size(); ++i) {
        const double logit = Linear(w, x[i]);
        const double p = Sigmoid(logit);
        const double weight = std::max(p * (1 - p), 1e-12);
        AddRow(x[i], weight, logit + (t[i] - p) / weight, a, b);
      }
    });
  }
  return w;
}

double EstimateAte(const CausalSample& sample, AteEstimator estimator) {
  const std::size_t n = sample.t.size();
  RML_CHECK(n > 0, "empty sample");
  if (estimator == AteEstimator::kDifferenceInMeans) {
    double sum[2] = {0, 0};
    double count[2] = {0, 0};
    for (std::size_t i = 0; i < n; ++i) {
      sum[sample.t[i]] += sample.y[i];
      count[sample.t[i]] += 1;
    }
    RML_CHECK(count[0] > 0 && count[1] > 0, "both arms need units");
    return sum[1] / count[1] - sum[0] / count[0];
  }

  std::vector<double> treated_model, control_model, propensity_model;
  if (estimator != AteEstimator::kIpw) {
    treated_model = FitArm(sample, 1);
    control_model = FitArm(sample, 0);
  }
  if (estimator != AteEstimator::kRegression) propensity_model = FitLogistic(sample.x, sample.t);

  // Clipping keeps one unit with e near 0 or 1 from taking over the IPW mean.
  constexpr double kClip = 0.01;
  double total = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const std::vector<double>& x = sample.x[i];
    const double y = sample.y[i];
    const bool treated = sample.t[i] == 1;
    double mu1 = 0, mu0 = 0, e = 0.5;
    if (!treated_model.empty()) {
      mu1 = Linear(treated_model, x);
      mu0 = Linear(control_model, x);
    }
    if (!propensity_model.empty()) {
      e = std::clamp(Sigmoid(Linear(propensity_model, x)), kClip, 1 - kClip);
    }
    switch (estimator) {
      case AteEstimator::kRegression:
        total += mu1 - mu0;
        break;
      case AteEstimator::kIpw:
        total += treated ? y / e : -y / (1 - e);
        break;
      case AteEstimator::kAipw:
        total += mu1 - mu0 + (treated ? (y - mu1) / e : -(y - mu0) / (1 - e));
        break;
      case AteEstimator::kDifferenceInMeans:
        break;
    }
  }
  return total / static_cast<double>(n);
}

CausalInferenceResult CompareEstimators(const CausalInferenceOptions& options) {
  RML_CHECK(options.replicates > 1, "need at least two replicates for a spread");
  struct Row {
    const char* name;
    bool randomized;
    AteEstimator estimator;
  };
  const Row rows[] = {
      {"difference in means, randomized", true, AteEstimator::kDifferenceInMeans},
      {"difference in means", false, AteEstimator::kDifferenceInMeans},
      {"regression adjustment", false, AteEstimator::kRegression},
      {"IPW", false, AteEstimator::kIpw},
      {"AIPW (doubly robust)", false, AteEstimator::kAipw},
  };
  constexpr std::size_t kRows = std::size(rows);
  std::vector<std::vector<double>> estimates(kRows);
  double spread = 0;
  for (std::int64_t r = 0; r < options.replicates; ++r) {
    CausalDataOptions data = options.data;
    data.seed = options.data.seed * 1'000'003 + static_cast<std::uint64_t>(r);
    const CausalSample observational = MakeCausalSample(data);
    data.randomized = true;
    const CausalSample randomized = MakeCausalSample(data);
    for (const double e : observational.true_propensity) spread += std::abs(e - 0.5) * 2;
    for (std::size_t row = 0; row < kRows; ++row) {
      const CausalSample& sample = rows[row].randomized ? randomized : observational;
      estimates[row].push_back(EstimateAte(sample, rows[row].estimator));
    }
  }

  CausalInferenceResult result;
  result.propensity_spread = spread / static_cast<double>(options.replicates * options.data.units);
  const auto count = static_cast<double>(options.replicates);
  for (std::size_t row = 0; row < kRows; ++row) {
    const std::vector<double>& values = estimates[row];
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / count;
    double variance = 0, squared_error = 0;
    for (const double v : values) {
      variance += (v - mean) * (v - mean);
      squared_error += (v - options.data.effect) * (v - options.data.effect);
    }
    result.estimators.push_back({.name = rows[row].name,
                                 .mean = mean,
                                 .bias = mean - options.data.effect,
                                 .standard_deviation = std::sqrt(variance / (count - 1)),
                                 .rmse = std::sqrt(squared_error / count)});
  }
  return result;
}

}  // namespace rml::examples

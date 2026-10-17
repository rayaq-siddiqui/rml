#include "examples/online_learning/online_learning.h"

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

double Dot(const std::vector<double>& a, const std::vector<double>& b) {
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

std::vector<double> SparseWeights(const StreamOptions& options, random::Generator& gen) {
  const auto d = static_cast<std::size_t>(options.features);
  std::vector<std::size_t> order(d);
  std::iota(order.begin(), order.end(), 0);
  for (std::size_t i = d - 1; i > 0; --i) std::swap(order[i], order[gen.UniformInt(i + 1)]);
  std::vector<double> weights(d, 0.0);
  for (std::int64_t i = 0; i < options.informative; ++i) {
    weights[order[static_cast<std::size_t>(i)]] = options.weight_scale * gen.NextNormal();
  }
  return weights;
}

void Accumulate(double p, int y, WindowScore& score) {
  constexpr double kClamp = 1e-12;
  const double clamped = std::clamp(p, kClamp, 1 - kClamp);
  score.log_loss -= y == 1 ? std::log(clamped) : std::log(1 - clamped);
  score.accuracy += (p > 0.5) == (y == 1);
}

WindowScore Average(WindowScore score, std::int64_t count) {
  const auto n = static_cast<double>(std::max<std::int64_t>(count, 1));
  return {score.log_loss / n, score.accuracy / n};
}

}  // namespace

Stream MakeStream(const StreamOptions& options) {
  RML_CHECK(
      options.features > 0 && options.informative > 0 && options.informative <= options.features,
      "need between one and `features` informative features");
  RML_CHECK(options.drift_step >= 0 && options.drift_step <= options.steps,
            "the drift step must lie in the stream");
  random::Generator gen(options.seed, /*stream=*/53);
  Stream stream;
  stream.weights_before = SparseWeights(options, gen);
  stream.weights_after = SparseWeights(options, gen);
  stream.drift_step = options.drift_step;
  stream.examples.resize(static_cast<std::size_t>(options.steps));
  for (std::int64_t t = 0; t < options.steps; ++t) {
    Example& example = stream.examples[static_cast<std::size_t>(t)];
    example.x.resize(static_cast<std::size_t>(options.features));
    for (double& v : example.x) v = gen.NextNormal();
    const std::vector<double>& w =
        t < options.drift_step ? stream.weights_before : stream.weights_after;
    example.y = gen.NextDouble() < Sigmoid(Dot(w, example.x)) ? 1 : 0;
  }
  return stream;
}

OnlineLearner::OnlineLearner(std::int64_t features, const LearnerOptions& options)
    : options_(options),
      weights_(static_cast<std::size_t>(features), 0.0),
      ftrl_z_(weights_.size(), 0.0),
      ftrl_n_(weights_.size(), 0.0) {
  RML_CHECK(features > 0, "need at least one feature");
}

void OnlineLearner::Fit(const std::vector<Example>& examples) {
  if (options_.kind != LearnerKind::kBatch) {
    for (const Example& example : examples) Update(example.x, example.y);
    return;
  }
  // Newton's method on the ridge-penalized log loss, which is strictly
  // convex, so a few steps from zero converge.
  const auto d = static_cast<std::int64_t>(weights_.size());
  constexpr int kNewtonSteps = 25;
  for (int step = 0; step < kNewtonSteps; ++step) {
    linalg::Matrix hessian(d, d);
    linalg::Matrix gradient(d, 1);
    for (std::int64_t a = 0; a < d; ++a) {
      hessian(a, a) = options_.batch_ridge;
      gradient(a, 0) = options_.batch_ridge * weights_[static_cast<std::size_t>(a)];
    }
    for (const Example& example : examples) {
      const double p = Sigmoid(Dot(weights_, example.x));
      const double curvature = p * (1 - p);
      for (std::int64_t a = 0; a < d; ++a) {
        const double xa = example.x[static_cast<std::size_t>(a)];
        gradient(a, 0) += (p - example.y) * xa;
        for (std::int64_t b = 0; b <= a; ++b) {
          hessian(a, b) += curvature * xa * example.x[static_cast<std::size_t>(b)];
        }
      }
    }
    for (std::int64_t a = 0; a < d; ++a) {
      for (std::int64_t b = a + 1; b < d; ++b) hessian(a, b) = hessian(b, a);
    }
    Expected<linalg::Matrix> factor = linalg::CholeskyFactor(hessian);
    RML_CHECK(factor.has_value(), "a ridge Hessian is positive definite");
    const linalg::Matrix delta = linalg::CholeskySolve(*factor, gradient);
    for (std::int64_t a = 0; a < d; ++a) weights_[static_cast<std::size_t>(a)] -= delta(a, 0);
  }
}

double OnlineLearner::Predict(const std::vector<double>& x) const {
  RML_CHECK(x.size() == weights_.size(), "example and weights differ in length");
  return Sigmoid(Dot(weights_, x));
}

void OnlineLearner::Update(const std::vector<double>& x, int y) {
  const double residual = Predict(x) - y;  // d log loss / d logit.
  ++updates_;
  switch (options_.kind) {
    case LearnerKind::kBatch:
      return;
    case LearnerKind::kDecayingSgd:
    case LearnerKind::kConstantSgd: {
      const double lr = options_.kind == LearnerKind::kConstantSgd
                            ? options_.constant_lr
                            : options_.decaying_lr / std::sqrt(static_cast<double>(updates_));
      for (std::size_t i = 0; i < weights_.size(); ++i) weights_[i] -= lr * residual * x[i];
      return;
    }
    case LearnerKind::kFtrl:
      for (std::size_t i = 0; i < weights_.size(); ++i) {
        const double g = residual * x[i];
        // sigma is the change in this coordinate's inverse step size, so z
        // stays the sum of gradients minus the proximal pull to each past w.
        const double sigma =
            (std::sqrt(ftrl_n_[i] + g * g) - std::sqrt(ftrl_n_[i])) / options_.ftrl_alpha;
        ftrl_z_[i] += g - sigma * weights_[i];
        ftrl_n_[i] += g * g;
        const double z = ftrl_z_[i];
        if (std::abs(z) <= options_.ftrl_l1) {
          weights_[i] = 0;
        } else {
          const double sign = z > 0 ? 1 : -1;
          weights_[i] = -(z - sign * options_.ftrl_l1) /
                        ((options_.ftrl_beta + std::sqrt(ftrl_n_[i])) / options_.ftrl_alpha +
                         options_.ftrl_l2);
        }
      }
      return;
  }
}

std::int64_t OnlineLearner::NonzeroWeights() const {
  return static_cast<std::int64_t>(
      std::count_if(weights_.begin(), weights_.end(), [](double w) { return w != 0; }));
}

std::vector<LearnerScore> CompareLearners(const OnlineLearningOptions& options) {
  const Stream stream = MakeStream(options.stream);
  const std::int64_t steps = options.stream.steps;
  const std::int64_t drift = stream.drift_step;
  RML_CHECK(options.warmup > 0 && options.warmup <= drift,
            "the warm-up prefix must end by the drift");
  RML_CHECK(drift + options.drift_window <= steps && options.final_window <= steps,
            "score windows must lie in the stream");
  const std::vector<Example> warmup(stream.examples.begin(),
                                    stream.examples.begin() + options.warmup);

  const auto score_stream = [&](const char* name, const auto& predict, const auto& update) {
    LearnerScore score{
        .name = name, .before_drift = {}, .after_drift = {}, .final = {}, .nonzero_weights = 0};
    for (std::int64_t t = options.warmup; t < steps; ++t) {
      const Example& example = stream.examples[static_cast<std::size_t>(t)];
      const double p = predict(t, example.x);
      if (t < drift) Accumulate(p, example.y, score.before_drift);
      if (t >= drift && t < drift + options.drift_window) {
        Accumulate(p, example.y, score.after_drift);
      }
      if (t >= steps - options.final_window) Accumulate(p, example.y, score.final);
      update(example);
    }
    score.before_drift = Average(score.before_drift, drift - options.warmup);
    score.after_drift = Average(score.after_drift, options.drift_window);
    score.final = Average(score.final, options.final_window);
    return score;
  };

  std::vector<LearnerScore> scores;
  scores.push_back(score_stream(
      "true model",
      [&](std::int64_t t, const std::vector<double>& x) {
        return Sigmoid(Dot(t < drift ? stream.weights_before : stream.weights_after, x));
      },
      [](const Example&) {}));
  scores.back().nonzero_weights = options.stream.informative;

  const std::pair<const char*, LearnerKind> learners[] = {
      {"batch on warm-up", LearnerKind::kBatch},
      {"SGD, a / sqrt(t)", LearnerKind::kDecayingSgd},
      {"SGD, constant", LearnerKind::kConstantSgd},
      {"FTRL-proximal", LearnerKind::kFtrl},
  };
  for (const auto& [name, kind] : learners) {
    LearnerOptions learner_options = options.learner;
    learner_options.kind = kind;
    OnlineLearner learner(options.stream.features, learner_options);
    learner.Fit(warmup);
    scores.push_back(score_stream(
        name, [&](std::int64_t, const std::vector<double>& x) { return learner.Predict(x); },
        [&](const Example& example) { learner.Update(example.x, example.y); }));
    scores.back().nonzero_weights = learner.NonzeroWeights();
  }
  return scores;
}

}  // namespace rml::examples

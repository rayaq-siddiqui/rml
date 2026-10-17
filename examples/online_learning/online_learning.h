#ifndef EXAMPLES_ONLINE_LEARNING_ONLINE_LEARNING_H_
#define EXAMPLES_ONLINE_LEARNING_ONLINE_LEARNING_H_

// Online learning: logistic regression updated one example at a time on a
// stream whose concept changes halfway through.
// https://rayaq.ca/ml-models/online-learning
//
// Each example is scored before its label is used to update the model
// (prequential, or test-then-train, evaluation), so every prediction is on
// data the learner has not seen. The labels follow a sparse logistic model
// whose informative features are redrawn at the drift step. Four learners:
// - batch: logistic regression fit by Newton's method on a warm-up prefix
//   and then frozen, the offline baseline;
// - SGD with a decaying step a / sqrt(t), which converges on a fixed concept
//   (its regret grows as sqrt(T)) but has nearly stopped moving by the time
//   the concept changes;
// - SGD with a constant step, noisier on a fixed concept but always able to
//   track a moving one;
// - FTRL-proximal (McMahan et al., 2013), per-coordinate AdaGrad steps with
//   an L1 penalty applied in closed form, which keeps most weights exactly
//   zero, as ad click models need when there are billions of features.
//
// RESULTS (defaults, seed 0: 20 features, 5 informative, drift at step
// 10000 of 20000, 1000 warm-up steps; prequential log loss):
//
//   Learner             Before drift   1000 after   Last 5000   Nonzeros
//   True model                 0.354        0.388       0.374          5
//   Batch on warm-up           0.362        1.388       1.305         20
//   SGD, a / sqrt(t)           0.360        0.994       0.379         20
//   SGD, constant 0.05         0.387        0.542       0.409         20
//   FTRL-proximal              0.357        0.699       0.377          8
//
// On the fixed concept the decaying step and FTRL come within 0.006 of the
// true model while the constant step pays for its noise. After the drift
// the frozen batch model falls to chance (50.6% accuracy), the decaying step
// takes thousands of steps to recover (58.2% accuracy in the first 1000),
// and the constant step recovers fastest (76.0%), but it settles at the
// worst loss of the three online learners. FTRL keeps 8 of 20 weights:
// the 5 current ones and a few of the old concept's, whose accumulated
// gradients have not yet drained below the L1 threshold. Seeds 1 to 3 give
// the same orderings.

#include <cstdint>
#include <string>
#include <vector>

namespace rml::examples {

struct StreamOptions {
  std::int64_t features = 20;
  std::int64_t informative = 5;  // Nonzero weights before and after the drift.
  std::int64_t steps = 20000;
  std::int64_t drift_step = 10000;
  double weight_scale = 1.5;  // Standard deviation of each informative weight.
  std::uint64_t seed = 0;
};

struct Example {
  std::vector<double> x;
  int y = 0;  // 0 or 1.
};

struct Stream {
  std::vector<Example> examples;
  std::vector<double> weights_before;
  std::vector<double> weights_after;
  std::int64_t drift_step = 0;
};

Stream MakeStream(const StreamOptions& options);

enum class LearnerKind { kBatch, kDecayingSgd, kConstantSgd, kFtrl };

struct LearnerOptions {
  LearnerKind kind = LearnerKind::kDecayingSgd;
  double decaying_lr = 0.5;  // Step a / sqrt(t) at the t-th update.
  double constant_lr = 0.05;
  double batch_ridge = 1;
  double ftrl_alpha = 0.5;
  double ftrl_beta = 1;
  double ftrl_l1 = 40;
  double ftrl_l2 = 1;
};

class OnlineLearner {
 public:
  OnlineLearner(std::int64_t features, const LearnerOptions& options);

  // Fits the batch learner on `examples` by Newton's method; other learners
  // take each example as an update in order.
  void Fit(const std::vector<Example>& examples);
  double Predict(const std::vector<double>& x) const;  // P(y = 1 | x).
  // Does nothing for the batch learner, which stays frozen once fit.
  void Update(const std::vector<double>& x, int y);

  const std::vector<double>& weights() const { return weights_; }
  std::int64_t NonzeroWeights() const;

 private:
  LearnerOptions options_;
  std::vector<double> weights_;
  std::vector<double> ftrl_z_;
  std::vector<double> ftrl_n_;
  std::int64_t updates_ = 0;
};

struct WindowScore {
  double log_loss = 0;
  double accuracy = 0;
};

struct OnlineLearningOptions {
  StreamOptions stream;
  LearnerOptions learner;
  std::int64_t warmup = 1000;        // Prefix the batch learner is fit on.
  std::int64_t drift_window = 1000;  // Steps scored right after the drift.
  std::int64_t final_window = 5000;  // Last steps of the stream.
};

struct LearnerScore {
  std::string name;
  WindowScore before_drift;  // From the end of the warm-up to the drift.
  WindowScore after_drift;   // The first drift_window steps after it.
  WindowScore final;         // The last final_window steps.
  std::int64_t nonzero_weights = 0;
};

// Scores the true logistic model and the four learners prequentially; every
// learner sees the warm-up prefix before scoring starts.
std::vector<LearnerScore> CompareLearners(const OnlineLearningOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_ONLINE_LEARNING_ONLINE_LEARNING_H_

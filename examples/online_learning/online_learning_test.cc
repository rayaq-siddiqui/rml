#include "examples/online_learning/online_learning.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"

namespace rml::examples {
namespace {

std::int64_t Nonzeros(const std::vector<double>& weights) {
  std::int64_t count = 0;
  for (const double w : weights) count += w != 0;
  return count;
}

TEST(MakeStreamTest, RedrawsSparseWeightsAtTheDrift) {
  StreamOptions options;
  options.steps = 400;
  options.drift_step = 100;
  const Stream stream = MakeStream(options);
  ASSERT_EQ(stream.examples.size(), 400u);
  EXPECT_EQ(stream.examples.front().x.size(), 20u);
  EXPECT_EQ(Nonzeros(stream.weights_before), 5);
  EXPECT_EQ(Nonzeros(stream.weights_after), 5);
  EXPECT_NE(stream.weights_before, stream.weights_after);
  EXPECT_EQ(stream.drift_step, 100);
  int positives = 0;
  for (const Example& example : stream.examples) positives += example.y;
  EXPECT_GT(positives, 100);
  EXPECT_LT(positives, 300);
}

TEST(OnlineLearnerTest, ConstantSgdTakesOneLogisticGradientStep) {
  LearnerOptions options;
  options.kind = LearnerKind::kConstantSgd;
  options.constant_lr = 0.1;
  OnlineLearner learner(2, options);
  EXPECT_DOUBLE_EQ(learner.Predict({1, 2}), 0.5);
  learner.Update({1, 2}, 1);
  EXPECT_DOUBLE_EQ(learner.weights()[0], 0.05);
  EXPECT_DOUBLE_EQ(learner.weights()[1], 0.1);
}

TEST(OnlineLearnerTest, FtrlZeroesCoordinatesWithinTheL1Threshold) {
  LearnerOptions options;
  options.kind = LearnerKind::kFtrl;
  options.ftrl_alpha = 0.5;
  options.ftrl_beta = 1;
  options.ftrl_l1 = 0.2;
  options.ftrl_l2 = 1;
  OnlineLearner learner(2, options);
  learner.Update({1, 0.1}, 1);
  // z = (-0.5, -0.05) and n = (0.25, 0.0025); only |z0| clears l1, and
  // w0 = (0.5 - 0.2) / ((1 + 0.5) / 0.5 + 1).
  EXPECT_DOUBLE_EQ(learner.weights()[0], 0.075);
  EXPECT_EQ(learner.weights()[1], 0);
  EXPECT_EQ(learner.NonzeroWeights(), 1);
}

TEST(OnlineLearnerTest, BatchFitRecoversTheWeightsAndThenStaysFrozen) {
  StreamOptions stream_options;
  stream_options.steps = 5000;
  stream_options.drift_step = 5000;
  const Stream stream = MakeStream(stream_options);
  LearnerOptions options;
  options.kind = LearnerKind::kBatch;
  OnlineLearner learner(stream_options.features, options);
  learner.Fit(stream.examples);
  for (std::size_t i = 0; i < stream.weights_before.size(); ++i) {
    EXPECT_NEAR(learner.weights()[i], stream.weights_before[i], 0.25) << "weight " << i;
  }
  const std::vector<double> fitted = learner.weights();
  learner.Update(stream.examples.front().x, 1 - stream.examples.front().y);
  EXPECT_EQ(learner.weights(), fitted);
}

TEST(CompareLearnersTest, DecayingStepsConvergeAndConstantStepsTrackTheDrift) {
  const std::vector<LearnerScore> scores = CompareLearners({});
  ASSERT_EQ(scores.size(), 5u);
  const LearnerScore& oracle = scores[0];
  const LearnerScore& batch = scores[1];
  const LearnerScore& decaying = scores[2];
  const LearnerScore& constant = scores[3];
  const LearnerScore& ftrl = scores[4];
  EXPECT_LT(oracle.before_drift.log_loss, decaying.before_drift.log_loss);
  EXPECT_LT(decaying.before_drift.log_loss, constant.before_drift.log_loss);
  EXPECT_LT(constant.after_drift.log_loss, ftrl.after_drift.log_loss);
  EXPECT_LT(ftrl.after_drift.log_loss, decaying.after_drift.log_loss);
  EXPECT_LT(decaying.after_drift.log_loss, batch.after_drift.log_loss);
  EXPECT_LT(decaying.final.log_loss, constant.final.log_loss);
  EXPECT_LT(batch.final.accuracy, 0.6);
  EXPECT_LT(ftrl.nonzero_weights, 10);
  EXPECT_EQ(decaying.nonzero_weights, 20);
}

}  // namespace
}  // namespace rml::examples

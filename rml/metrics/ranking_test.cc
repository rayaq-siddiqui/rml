#include "rml/metrics/ranking.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::metrics {
namespace {

Tensor Labels(const std::vector<std::int32_t>& v) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(v.size())}, v);
}
Tensor Scores(const std::vector<float>& v) {
  return Tensor::FromValues<float>(Shape{static_cast<std::int64_t>(v.size())}, v);
}

// The scikit-learn docs example: roc_auc_score = 0.75, average_precision = 0.8333.
const Tensor kTrue = Labels({0, 0, 1, 1});
const Tensor kScores = Scores({0.1f, 0.4f, 0.35f, 0.8f});

TEST(RocTest, CurvePoints) {
  const Roc roc = RocCurve(kTrue, kScores);
  const std::vector<float> fpr = {0, 0, 0.5f, 0.5f, 1};
  const std::vector<float> tpr = {0, 0.5f, 0.5f, 1, 1};
  EXPECT_EQ(roc.fpr, fpr);
  EXPECT_EQ(roc.tpr, tpr);
  EXPECT_TRUE(std::isinf(roc.thresholds[0]));
  EXPECT_FLOAT_EQ(roc.thresholds[1], 0.8f);
  EXPECT_FLOAT_EQ(RocAuc(kTrue, kScores), 0.75f);
}

TEST(RocTest, TiesCountHalf) {
  EXPECT_FLOAT_EQ(RocAuc(Labels({0, 1}), Scores({0.5f, 0.5f})), 0.5f);
  EXPECT_FLOAT_EQ(RocAuc(Labels({0, 1, 1}), Scores({0.3f, 0.3f, 0.9f})), 0.75f);
}

TEST(RocTest, MatchesPairwiseRanking) {
  random::Generator gen(7);
  std::vector<std::int32_t> labels;
  std::vector<float> scores;
  for (int i = 0; i < 300; ++i) {
    labels.push_back(gen.NextFloat() < 0.3f ? 1 : 0);
    // Coarse scores so there are many ties.
    scores.push_back(std::round((gen.NextFloat() + 0.3f * static_cast<float>(labels.back())) * 20) /
                     20);
  }
  double wins = 0;
  double pairs = 0;
  for (std::size_t i = 0; i < labels.size(); ++i) {
    for (std::size_t j = 0; j < labels.size(); ++j) {
      if (labels[i] != 1 || labels[j] != 0) continue;
      pairs += 1;
      wins += scores[i] > scores[j] ? 1 : scores[i] == scores[j] ? 0.5 : 0;
    }
  }
  EXPECT_NEAR(RocAuc(Labels(labels), Scores(scores)), wins / pairs, 1e-6);
}

TEST(RocTest, UndefinedWithOneClass) {
  EXPECT_TRUE(std::isnan(RocAuc(Labels({1, 1}), Scores({0.2f, 0.4f}))));
  EXPECT_TRUE(std::isnan(RocAuc(Labels({0, 0}), Scores({0.2f, 0.4f}))));
}

TEST(PrecisionRecallTest, CurveAndAveragePrecision) {
  const PrecisionRecall pr = PrecisionRecallCurve(kTrue, kScores);
  const std::vector<float> recall = {0, 0.5f, 0.5f, 1, 1};
  EXPECT_EQ(pr.recall, recall);
  ASSERT_EQ(pr.precision.size(), 5u);
  EXPECT_FLOAT_EQ(pr.precision[0], 1);
  EXPECT_FLOAT_EQ(pr.precision[1], 1);
  EXPECT_FLOAT_EQ(pr.precision[2], 0.5f);
  EXPECT_NEAR(pr.precision[3], 2.0 / 3, 1e-6);
  EXPECT_FLOAT_EQ(pr.precision[4], 0.5f);
  // 0.5 * 1 + 0.5 * 2/3
  EXPECT_NEAR(AveragePrecision(kTrue, kScores), 0.833333, 1e-6);
  // trapezoids: 0.5 * (1 + 1) / 2 + 0 + 0.5 * (0.5 + 2/3) / 2
  EXPECT_NEAR(PrAuc(kTrue, kScores), 0.5 + 0.25 * (0.5 + 2.0 / 3), 1e-6);
}

TEST(PrecisionRecallTest, PerfectRankingScoresOne) {
  const Tensor labels = Labels({0, 1, 0, 1, 1});
  const Tensor scores = Scores({0.1f, 0.9f, 0.2f, 0.8f, 0.7f});
  EXPECT_FLOAT_EQ(AveragePrecision(labels, scores), 1);
  EXPECT_FLOAT_EQ(RocAuc(labels, scores), 1);
  EXPECT_TRUE(std::isnan(AveragePrecision(Labels({0, 0}), Scores({0.1f, 0.2f}))));
}

}  // namespace
}  // namespace rml::metrics

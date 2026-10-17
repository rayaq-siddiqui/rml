#include "examples/learning_to_rank/learning_to_rank.h"

#include <cmath>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"

namespace rml::examples {
namespace {

TEST(NdcgTest, MatchesAHandComputedList) {
  // Ranked order: labels 1, 3, 0. DCG = 1 + 7 / log2(3); ideal 7 + 1 / log2(3).
  const std::vector<int> labels = {3, 1, 0};
  const std::vector<double> scores = {0.5, 0.9, 0.1};
  const double expected = (1 + 7 / std::log2(3.0)) / (7 + 1 / std::log2(3.0));
  EXPECT_NEAR(Ndcg(labels, scores, 0), expected, 1e-12);
  EXPECT_NEAR(Ndcg(labels, scores, 1), 1.0 / 7, 1e-12);
  EXPECT_DOUBLE_EQ(Ndcg(labels, {3, 2, 1}, 0), 1);
  EXPECT_DOUBLE_EQ(Ndcg({0, 0}, {1, 2}, 0), 1);
}

TEST(PairwiseAccuracyTest, CountsOrderedPairsWithDifferentLabels) {
  // Pairs (3>1), (3>0), (1>0): the first is inverted.
  EXPECT_DOUBLE_EQ(PairwiseAccuracy({3, 1, 0}, {0.5, 0.9, 0.1}), 2.0 / 3);
}

TEST(PairwiseLossTest, GradientMatchesFiniteDifferences) {
  const std::vector<int> labels = {2, 0, 4, 1, 1};
  const std::vector<double> scores = {0.3, -0.2, 0.1, 0.8, -1.0};
  std::vector<double> gradient, unused;
  PairwiseLoss(labels, scores, /*lambda_weighting=*/false, gradient);
  const double h = 1e-6;
  for (std::size_t i = 0; i < scores.size(); ++i) {
    std::vector<double> up = scores, down = scores;
    up[i] += h;
    down[i] -= h;
    const double numeric =
        (PairwiseLoss(labels, up, false, unused) - PairwiseLoss(labels, down, false, unused)) /
        (2 * h);
    EXPECT_NEAR(gradient[i], numeric, 1e-6) << "document " << i;
  }
}

TEST(PairwiseLossTest, LambdasScaleRankNetGradientsByTheNdcgAtStake) {
  // The pair (0, 1) swaps positions 1 and 2, the pair (0, 2) positions 1
  // and 3, which costs more NDCG; both pull less than RankNet's raw pairs.
  std::vector<double> ranknet, lambdas;
  const std::vector<int> labels = {1, 0, 0};
  const std::vector<double> scores = {0, 0, 0};
  PairwiseLoss(labels, scores, false, ranknet);
  PairwiseLoss(labels, scores, true, lambdas);
  EXPECT_NEAR(lambdas[0] + lambdas[1] + lambdas[2], 0, 1e-15);
  EXPECT_LT(lambdas[0], 0);
  EXPECT_LT(std::abs(lambdas[0]), std::abs(ranknet[0]));
  EXPECT_GT(lambdas[2], lambdas[1]);
  EXPECT_DOUBLE_EQ(ranknet[1], ranknet[2]);
}

TEST(TrainRankerTest, PairwiseTrainingRanksSeparableQueriesPerfectly) {
  RankingDataOptions options{
      .queries = 20, .documents = 10, .exact_match_threshold = 1e9, .label_noise = 0};
  const std::vector<Query> queries = MakeQueries(options);
  const std::vector<double> weights =
      TrainRanker(queries, {.objective = RankingObjective::kPairwise, .epochs = 200});
  // Without noise and exact matches the label is a step function of x1.
  EXPECT_GT(Evaluate(weights, queries).pairwise_accuracy, 0.99);
}

class CompareRankersTest : public testing::TestWithParam<std::uint64_t> {};

TEST_P(CompareRankersTest, EachObjectiveWinsTheMetricItOptimizes) {
  LearningToRankOptions options;
  options.data.seed = GetParam();
  const LearningToRankResult result = CompareRankers(options);
  ASSERT_EQ(result.rankers.size(), 3u);
  const RankerResult& pointwise = result.rankers[0];
  const RankerResult& pairwise = result.rankers[1];
  const RankerResult& listwise = result.rankers[2];
  EXPECT_GT(listwise.test.ndcg_at_5, pointwise.test.ndcg_at_5 + 0.05);
  EXPECT_GT(listwise.test.ndcg_at_5, pairwise.test.ndcg_at_5 + 0.05);
  EXPECT_GT(listwise.test.ndcg, pairwise.test.ndcg);
  EXPECT_GT(pairwise.test.pairwise_accuracy, pointwise.test.pairwise_accuracy);
  EXPECT_GT(pairwise.test.pairwise_accuracy, listwise.test.pairwise_accuracy + 0.05);
  // LambdaRank leans on the rare feature that decides the top of the list.
  auto ratio = [](const RankerResult& r) { return r.weights[0] / r.weights[1]; };
  EXPECT_GT(ratio(listwise), 1);
  EXPECT_LT(ratio(pairwise), 0.6);
  EXPECT_LT(ratio(pointwise), 0.7);
}

INSTANTIATE_TEST_SUITE_P(Seeds, CompareRankersTest, testing::Values(0, 1));

}  // namespace
}  // namespace rml::examples

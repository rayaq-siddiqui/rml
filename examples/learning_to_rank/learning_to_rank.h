#ifndef EXAMPLES_LEARNING_TO_RANK_LEARNING_TO_RANK_H_
#define EXAMPLES_LEARNING_TO_RANK_LEARNING_TO_RANK_H_

// Learning to rank: pointwise, pairwise and listwise training of one linear
// scorer, judged by how well it orders each query's documents.
// https://rayaq.ca/ml-models/learning-to-rank
//
// Each query has a list of documents with feature vectors and graded
// relevance labels 0 to 4. The model scores every document with w . x and
// sorts by score; only the order within a query matters. Three ways to fit w:
// - pointwise: least-squares regression of the label on the features, which
//   treats every document on its own;
// - pairwise (RankNet): logistic loss on the score difference of every pair
//   of documents in a query with different labels, so it learns the order
//   directly but counts a swap at positions 40 and 41 as much as one at 1
//   and 2;
// - listwise (LambdaRank): the RankNet gradient of each pair scaled by how
//   much swapping the two would change NDCG, the metric itself, which
//   concentrates training on the top of the list.
//
// NDCG@k sums (2^label - 1) / log2(1 + position) over the first k positions
// and divides by the same sum for the ideal order, so 1 is a perfect top k.
//
// The synthetic labels are built so the three disagree: a rare "exact
// match" feature x0 > 1.5 makes a document a 4, while the bulk 0-to-3 grades
// follow a second feature x1. No linear scorer gets both right; regression
// and RankNet are dominated by the many bulk documents and pairs and weight
// x1, while LambdaRank shifts weight to x0 because its pairs at the top cost
// the most NDCG.
//
// Over seeds 0 to 3 (200 training and 100 test queries of 30 documents)
// LambdaRank reaches a test NDCG@5 of 0.75 to 0.76 against 0.64 to 0.69 for
// regression and 0.61 to 0.66 for RankNet, with x0 weighted 1.3 to 1.5 times
// x1 against about 0.4 for the other two. RankNet in turn orders the most
// pairs correctly (0.86 to 0.87, LambdaRank 0.76 to 0.78): it optimizes
// what it measures, and so does LambdaRank.

#include <cstdint>
#include <string>
#include <vector>

namespace rml::examples {

inline constexpr int kMaxLabel = 4;

struct Query {
  std::vector<std::vector<double>> features;  // One row per document.
  std::vector<int> labels;
};

struct RankingDataOptions {
  std::int64_t queries = 200;
  std::int64_t documents = 30;  // Per query.
  std::int64_t features = 6;
  double exact_match_threshold = 1.5;  // x0 above this is a 4.
  double label_noise = 0.5;            // On x1 before it is bucketed.
  std::uint64_t seed = 0;
};

std::vector<Query> MakeQueries(const RankingDataOptions& options);

double Score(const std::vector<double>& weights, const std::vector<double>& features);

// NDCG of the order given by `scores` at cutoff k (k <= 0 means the whole
// list); 1 when the query has no relevant document.
double Ndcg(const std::vector<int>& labels, const std::vector<double>& scores, std::int64_t k);

// Fraction of pairs with different labels whose scores are in the same order.
double PairwiseAccuracy(const std::vector<int>& labels, const std::vector<double>& scores);

// The RankNet loss of one query, sum over pairs with label_i > label_j of
// log(1 + exp(-(s_i - s_j))), and its gradient with respect to the scores.
// With `lambda_weighting`, each pair's gradient is scaled by the |change in
// NDCG| from swapping the two documents in the current order: LambdaRank.
// The loss returned is always the plain RankNet loss.
double PairwiseLoss(const std::vector<int>& labels, const std::vector<double>& scores,
                    bool lambda_weighting, std::vector<double>& score_gradient);

enum class RankingObjective { kPointwise, kPairwise, kListwise };

struct RankerOptions {
  RankingObjective objective = RankingObjective::kListwise;
  int epochs = 100;  // Full-batch gradient steps for the pair objectives.
  double learning_rate = 0.5;
  double ridge = 1e-3;  // Pointwise only.
};

std::vector<double> TrainRanker(const std::vector<Query>& queries, const RankerOptions& options);

struct RankingScores {
  double ndcg_at_5 = 0;
  double ndcg = 0;
  double pairwise_accuracy = 0;
};

// Each metric averaged over the queries.
RankingScores Evaluate(const std::vector<double>& weights, const std::vector<Query>& queries);

struct LearningToRankOptions {
  RankingDataOptions data;
  std::int64_t test_queries = 100;
  RankerOptions ranker;
};

struct RankerResult {
  std::string name;
  std::vector<double> weights;
  RankingScores test;
};

struct LearningToRankResult {
  // Pointwise, pairwise, listwise.
  std::vector<RankerResult> rankers;
};

LearningToRankResult CompareRankers(const LearningToRankOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_LEARNING_TO_RANK_LEARNING_TO_RANK_H_

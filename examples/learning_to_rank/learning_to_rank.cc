#include "examples/learning_to_rank/learning_to_rank.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/linalg/cholesky.h"
#include "rml/linalg/matrix.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

double Gain(int label) { return std::exp2(label) - 1; }

double Discount(std::size_t position) { return 1 / std::log2(static_cast<double>(position) + 2); }

// Document indices from the highest score down; ties keep document order.
std::vector<std::size_t> RankByScore(const std::vector<double>& scores) {
  std::vector<std::size_t> order(scores.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });
  return order;
}

double IdealDcg(const std::vector<int>& labels, std::size_t k) {
  std::vector<int> sorted = labels;
  std::sort(sorted.begin(), sorted.end(), std::greater<>());
  double dcg = 0;
  for (std::size_t p = 0; p < std::min(k, sorted.size()); ++p) dcg += Gain(sorted[p]) * Discount(p);
  return dcg;
}

}  // namespace

std::vector<Query> MakeQueries(const RankingDataOptions& options) {
  RML_CHECK(options.queries > 0 && options.documents > 1 && options.features >= 2,
            "need queries with at least two documents and two features");
  random::Generator gen(options.seed, /*stream=*/47);
  std::vector<Query> queries(static_cast<std::size_t>(options.queries));
  for (Query& query : queries) {
    for (std::int64_t d = 0; d < options.documents; ++d) {
      std::vector<double> x(static_cast<std::size_t>(options.features));
      for (double& v : x) v = gen.NextNormal();
      int label = kMaxLabel;
      if (x[0] <= options.exact_match_threshold) {
        const double bulk = x[1] + options.label_noise * gen.NextNormal() + 1.5;
        label = std::clamp(static_cast<int>(std::floor(bulk)), 0, kMaxLabel - 1);
      }
      query.features.push_back(std::move(x));
      query.labels.push_back(label);
    }
  }
  return queries;
}

double Score(const std::vector<double>& weights, const std::vector<double>& features) {
  RML_CHECK(weights.size() == features.size(), "weights and features differ in length");
  return std::inner_product(weights.begin(), weights.end(), features.begin(), 0.0);
}

double Ndcg(const std::vector<int>& labels, const std::vector<double>& scores, std::int64_t k) {
  RML_CHECK(labels.size() == scores.size(), "labels and scores differ in length");
  const std::size_t cutoff = k > 0 ? static_cast<std::size_t>(k) : labels.size();
  const double ideal = IdealDcg(labels, cutoff);
  if (ideal == 0) return 1;
  const std::vector<std::size_t> order = RankByScore(scores);
  double dcg = 0;
  for (std::size_t p = 0; p < std::min(cutoff, order.size()); ++p) {
    dcg += Gain(labels[order[p]]) * Discount(p);
  }
  return dcg / ideal;
}

double PairwiseAccuracy(const std::vector<int>& labels, const std::vector<double>& scores) {
  std::int64_t correct = 0, pairs = 0;
  for (std::size_t i = 0; i < labels.size(); ++i) {
    for (std::size_t j = 0; j < labels.size(); ++j) {
      if (labels[i] <= labels[j]) continue;
      ++pairs;
      correct += scores[i] > scores[j];
    }
  }
  return pairs > 0 ? static_cast<double>(correct) / static_cast<double>(pairs) : 1;
}

double PairwiseLoss(const std::vector<int>& labels, const std::vector<double>& scores,
                    bool lambda_weighting, std::vector<double>& score_gradient) {
  const std::size_t n = labels.size();
  score_gradient.assign(n, 0.0);
  std::vector<double> discount(n, 0.0);
  double ideal = 1;
  if (lambda_weighting) {
    const std::vector<std::size_t> order = RankByScore(scores);
    for (std::size_t p = 0; p < n; ++p) discount[order[p]] = Discount(p);
    ideal = IdealDcg(labels, n);
    if (ideal == 0) return 0;
  }
  double loss = 0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      if (labels[i] <= labels[j]) continue;
      const double margin = scores[i] - scores[j];
      // log(1 + e^-m), computed so neither branch overflows.
      loss += margin > 0 ? std::log1p(std::exp(-margin)) : -margin + std::log1p(std::exp(margin));
      double pull = -1 / (1 + std::exp(margin));  // d loss / d margin.
      if (lambda_weighting) {
        // Swapping i and j exchanges their discounts.
        pull *= std::abs((Gain(labels[i]) - Gain(labels[j])) * (discount[i] - discount[j])) / ideal;
      }
      score_gradient[i] += pull;
      score_gradient[j] -= pull;
    }
  }
  return loss;
}

std::vector<double> TrainRanker(const std::vector<Query>& queries, const RankerOptions& options) {
  RML_CHECK(!queries.empty() && !queries.front().features.empty(), "no documents to rank");
  const auto d = static_cast<std::int64_t>(queries.front().features.front().size());
  std::vector<double> weights(static_cast<std::size_t>(d), 0.0);
  if (options.objective == RankingObjective::kPointwise) {
    linalg::Matrix gram(d, d);
    linalg::Matrix rhs(d, 1);
    for (std::int64_t a = 0; a < d; ++a) gram(a, a) = options.ridge;
    for (const Query& query : queries) {
      for (std::size_t doc = 0; doc < query.labels.size(); ++doc) {
        const std::vector<double>& x = query.features[doc];
        for (std::int64_t a = 0; a < d; ++a) {
          const auto ua = static_cast<std::size_t>(a);
          rhs(a, 0) += x[ua] * query.labels[doc];
          for (std::int64_t b = 0; b <= a; ++b)
            gram(a, b) += x[ua] * x[static_cast<std::size_t>(b)];
        }
      }
    }
    Expected<linalg::Matrix> factor = linalg::CholeskyFactor(gram);
    RML_CHECK(factor.has_value(), "a ridge Gram matrix is positive definite");
    const linalg::Matrix solution = linalg::CholeskySolve(*factor, rhs);
    for (std::int64_t a = 0; a < d; ++a) weights[static_cast<std::size_t>(a)] = solution(a, 0);
    return weights;
  }

  const bool lambda_weighting = options.objective == RankingObjective::kListwise;
  const auto num_queries = static_cast<double>(queries.size());
  std::vector<double> scores, score_gradient, gradient(weights.size());
  for (int epoch = 0; epoch < options.epochs; ++epoch) {
    std::fill(gradient.begin(), gradient.end(), 0.0);
    for (const Query& query : queries) {
      scores.clear();
      for (const auto& x : query.features) scores.push_back(Score(weights, x));
      // Each query's pair gradients are normalized by its pair count so
      // that every query weighs the same.
      std::int64_t pairs = 0;
      for (const int a : query.labels) {
        for (const int b : query.labels) pairs += a > b;
      }
      if (pairs == 0) continue;
      PairwiseLoss(query.labels, scores, lambda_weighting, score_gradient);
      double scale = 1 / static_cast<double>(pairs);
      // LambdaRank's |delta NDCG| is already a fraction of the whole list's
      // NDCG, so its gradients are not averaged over pairs.
      if (lambda_weighting) scale = 1;
      for (std::size_t doc = 0; doc < scores.size(); ++doc) {
        for (std::size_t a = 0; a < weights.size(); ++a) {
          gradient[a] += scale * score_gradient[doc] * query.features[doc][a];
        }
      }
    }
    for (std::size_t a = 0; a < weights.size(); ++a) {
      weights[a] -= options.learning_rate * gradient[a] / num_queries;
    }
  }
  return weights;
}

RankingScores Evaluate(const std::vector<double>& weights, const std::vector<Query>& queries) {
  RankingScores total;
  std::vector<double> scores;
  for (const Query& query : queries) {
    scores.clear();
    for (const auto& x : query.features) scores.push_back(Score(weights, x));
    total.ndcg_at_5 += Ndcg(query.labels, scores, 5);
    total.ndcg += Ndcg(query.labels, scores, 0);
    total.pairwise_accuracy += PairwiseAccuracy(query.labels, scores);
  }
  const auto n = static_cast<double>(queries.size());
  return {total.ndcg_at_5 / n, total.ndcg / n, total.pairwise_accuracy / n};
}

LearningToRankResult CompareRankers(const LearningToRankOptions& options) {
  const std::vector<Query> train = MakeQueries(options.data);
  RankingDataOptions test_options = options.data;
  test_options.queries = options.test_queries;
  test_options.seed = options.data.seed + 1'000'003;
  const std::vector<Query> test = MakeQueries(test_options);

  LearningToRankResult result;
  const std::pair<const char*, RankingObjective> objectives[] = {
      {"pointwise regression", RankingObjective::kPointwise},
      {"pairwise (RankNet)", RankingObjective::kPairwise},
      {"listwise (LambdaRank)", RankingObjective::kListwise},
  };
  for (const auto& [name, objective] : objectives) {
    RankerOptions ranker = options.ranker;
    ranker.objective = objective;
    std::vector<double> weights = TrainRanker(train, ranker);
    const RankingScores scores = Evaluate(weights, test);
    result.rankers.push_back({name, std::move(weights), scores});
  }
  return result;
}

}  // namespace rml::examples

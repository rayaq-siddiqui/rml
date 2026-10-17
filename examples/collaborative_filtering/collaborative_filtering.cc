#include "examples/collaborative_filtering/collaborative_filtering.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/linalg/cholesky.h"
#include "rml/linalg/matrix.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

constexpr double kMeanRating = 3;
constexpr double kBiasSpread = 0.5;

using Neighbours = std::vector<std::vector<std::pair<std::int32_t, double>>>;

// For each user (by_user) or each item, the other side's index and the
// rating.
Neighbours GroupRatings(const std::vector<Rating>& ratings, std::int32_t count, bool by_user) {
  Neighbours groups(static_cast<std::size_t>(count));
  for (const Rating& r : ratings) {
    groups[static_cast<std::size_t>(by_user ? r.user : r.item)].emplace_back(
        by_user ? r.item : r.user, r.value);
  }
  return groups;
}

double MeanRating(const std::vector<Rating>& ratings) {
  double total = 0;
  for (const Rating& r : ratings) total += r.value;
  return total / static_cast<double>(ratings.size());
}

// One half-sweep of ALS: with `other` fixed, each row of `solved` ([factors,
// bias]) becomes the ridge solution for its ratings. The other side's row
// enters as [factors, 1] and its bias as an offset, so every solve is
// (rank + 1) x (rank + 1).
void SolveSide(const Neighbours& groups, const std::vector<double>& other, double mean,
               std::int64_t rank, double lambda, std::vector<double>& solved) {
  const std::int64_t width = rank + 1;
  for (std::size_t row = 0; row < groups.size(); ++row) {
    linalg::Matrix gram(width, width);
    linalg::Matrix rhs(width, 1);
    for (std::int64_t a = 0; a < width; ++a) gram(a, a) = lambda;
    for (const auto& [index, value] : groups[row]) {
      const double* x = other.data() + static_cast<std::ptrdiff_t>(index) * width;
      const double target = value - mean - x[rank];
      for (std::int64_t a = 0; a < width; ++a) {
        const double xa = a < rank ? x[a] : 1.0;
        rhs(a, 0) += xa * target;
        for (std::int64_t b = 0; b <= a; ++b) gram(a, b) += xa * (b < rank ? x[b] : 1.0);
      }
    }
    Expected<linalg::Matrix> factor = linalg::CholeskyFactor(gram);
    RML_CHECK(factor.has_value(), "a ridge Gram matrix is positive definite");
    const linalg::Matrix solution = linalg::CholeskySolve(*factor, rhs);
    for (std::int64_t a = 0; a < width; ++a) {
      solved[row * static_cast<std::size_t>(width) + static_cast<std::size_t>(a)] = solution(a, 0);
    }
  }
}

}  // namespace

Ratings MakeRatings(const RatingsOptions& options) {
  RML_CHECK(options.users > 0 && options.items > 0 && options.rank > 0, "empty ratings");
  random::Generator gen(options.seed, /*stream=*/41);
  // Each factor entry has variance 1 / sqrt(rank), so p . q has variance 1.
  const float factor_scale = 1 / std::pow(static_cast<float>(options.rank), 0.25f);
  const auto bias_spread = static_cast<float>(kBiasSpread);
  auto draw = [&](std::int32_t count, std::vector<float>& bias, std::vector<float>& factors) {
    bias.resize(static_cast<std::size_t>(count));
    factors.resize(static_cast<std::size_t>(count * options.rank));
    for (float& b : bias) b = bias_spread * gen.NextNormal();
    for (float& f : factors) f = factor_scale * gen.NextNormal();
  };
  std::vector<float> user_bias, user_factors, item_bias, item_factors;
  draw(options.users, user_bias, user_factors);
  draw(options.items, item_bias, item_factors);

  Ratings data{.users = options.users, .items = options.items, .train = {}, .test = {}};
  for (std::int32_t u = 0; u < options.users; ++u) {
    for (std::int32_t i = 0; i < options.items; ++i) {
      if (gen.NextFloat() >= options.density) continue;
      double value = kMeanRating + user_bias[static_cast<std::size_t>(u)] +
                     item_bias[static_cast<std::size_t>(i)] + options.noise * gen.NextNormal();
      for (std::int64_t k = 0; k < options.rank; ++k) {
        value += user_factors[static_cast<std::size_t>(u * options.rank + k)] *
                 item_factors[static_cast<std::size_t>(i * options.rank + k)];
      }
      const Rating rating{.user = u, .item = i, .value = static_cast<float>(value)};
      (gen.NextFloat() < options.test_fraction ? data.test : data.train).push_back(rating);
    }
  }
  RML_CHECK(!data.train.empty() && !data.test.empty(), "density too low for any ratings");
  return data;
}

double Baseline::operator()(std::int32_t user, std::int32_t item) const {
  return mean + user_bias[static_cast<std::size_t>(user)] +
         item_bias[static_cast<std::size_t>(item)];
}

Baseline FitBaseline(const Ratings& data, double lambda, int sweeps) {
  Baseline baseline{.mean = MeanRating(data.train),
                    .user_bias = std::vector<double>(static_cast<std::size_t>(data.users)),
                    .item_bias = std::vector<double>(static_cast<std::size_t>(data.items))};
  const Neighbours by_user = GroupRatings(data.train, data.users, /*by_user=*/true);
  const Neighbours by_item = GroupRatings(data.train, data.items, /*by_user=*/false);
  // Each bias is the shrunk mean of its residuals: sum / (count + lambda).
  auto update = [&](const Neighbours& groups, const std::vector<double>& other,
                    std::vector<double>& bias) {
    for (std::size_t row = 0; row < groups.size(); ++row) {
      double total = 0;
      for (const auto& [index, value] : groups[row]) {
        total += value - baseline.mean - other[static_cast<std::size_t>(index)];
      }
      bias[row] = total / (static_cast<double>(groups[row].size()) + lambda);
    }
  };
  for (int s = 0; s < sweeps; ++s) {
    update(by_item, baseline.user_bias, baseline.item_bias);
    update(by_user, baseline.item_bias, baseline.user_bias);
  }
  return baseline;
}

ItemKnn::ItemKnn(const Ratings& data, Baseline baseline, std::int64_t k, double shrinkage)
    : baseline_(std::move(baseline)),
      items_(data.items),
      k_(k),
      similarity_(static_cast<std::size_t>(data.items) * static_cast<std::size_t>(data.items)),
      user_residuals_(static_cast<std::size_t>(data.users)) {
  for (const Rating& r : data.train) {
    user_residuals_[static_cast<std::size_t>(r.user)].emplace_back(
        r.item, r.value - baseline_(r.user, r.item));
  }
  // Sums over the users who rated both items of each pair: the residual
  // product, each item's squared residual, and the count.
  const auto pairs = static_cast<std::size_t>(items_) * static_cast<std::size_t>(items_);
  std::vector<double> dot(pairs), square_a(pairs), square_b(pairs), common(pairs);
  for (const auto& rated : user_residuals_) {
    for (const auto& [a, za] : rated) {
      for (const auto& [b, zb] : rated) {
        const std::size_t p = static_cast<std::size_t>(a) * static_cast<std::size_t>(items_) +
                              static_cast<std::size_t>(b);
        dot[p] += za * zb;
        square_a[p] += za * za;
        square_b[p] += zb * zb;
        common[p] += 1;
      }
    }
  }
  for (std::size_t p = 0; p < pairs; ++p) {
    if (common[p] == 0 || square_a[p] == 0 || square_b[p] == 0) continue;
    similarity_[p] =
        dot[p] / std::sqrt(square_a[p] * square_b[p]) * common[p] / (common[p] + shrinkage);
  }
}

double ItemKnn::similarity(std::int32_t a, std::int32_t b) const {
  return similarity_[static_cast<std::size_t>(a) * static_cast<std::size_t>(items_) +
                     static_cast<std::size_t>(b)];
}

double ItemKnn::operator()(std::int32_t user, std::int32_t item) const {
  std::vector<std::pair<double, double>> neighbours;  // (similarity, residual)
  for (const auto& [rated, residual] : user_residuals_[static_cast<std::size_t>(user)]) {
    const double s = similarity(item, rated);
    if (rated != item && s > 0) neighbours.emplace_back(s, residual);
  }
  const auto keep = std::min(static_cast<std::size_t>(k_), neighbours.size());
  std::partial_sort(neighbours.begin(), neighbours.begin() + static_cast<std::ptrdiff_t>(keep),
                    neighbours.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
  double weighted = 0, weight = 0;
  for (std::size_t n = 0; n < keep; ++n) {
    weighted += neighbours[n].first * neighbours[n].second;
    weight += neighbours[n].first;
  }
  return baseline_(user, item) + (weight > 0 ? weighted / weight : 0);
}

MatrixFactorization::MatrixFactorization(const Ratings& data, const FactorizationOptions& options)
    : rank_(options.rank), mean_(MeanRating(data.train)) {
  RML_CHECK(options.rank > 0 && options.lambda > 0, "rank and lambda must be positive");
  const auto width = static_cast<std::size_t>(rank_ + 1);
  user_.assign(static_cast<std::size_t>(data.users) * width, 0.0);
  item_.assign(static_cast<std::size_t>(data.items) * width, 0.0);
  // Small random item factors break the symmetry; with all of them zero
  // every user solve would return zero factors.
  random::Generator gen(options.seed, /*stream=*/43);
  for (std::size_t i = 0; i < item_.size(); ++i) {
    if (i % width != width - 1) item_[i] = 0.1 * gen.NextNormal();
  }
  const Neighbours by_user = GroupRatings(data.train, data.users, /*by_user=*/true);
  const Neighbours by_item = GroupRatings(data.train, data.items, /*by_user=*/false);
  for (int s = 0; s < options.sweeps; ++s) {
    SolveSide(by_user, item_, mean_, rank_, options.lambda, user_);
    SolveSide(by_item, user_, mean_, rank_, options.lambda, item_);
    sweep_rmse_.push_back(Rmse(*this, data.train));
  }
}

double MatrixFactorization::operator()(std::int32_t user, std::int32_t item) const {
  const auto width = static_cast<std::size_t>(rank_ + 1);
  const double* p = user_.data() + static_cast<std::size_t>(user) * width;
  const double* q = item_.data() + static_cast<std::size_t>(item) * width;
  double value = mean_ + p[rank_] + q[rank_];
  for (std::int64_t k = 0; k < rank_; ++k) value += p[k] * q[k];
  return value;
}

CollaborativeFilteringResult CompareRecommenders(const CollaborativeFilteringOptions& options) {
  const Ratings data = MakeRatings(options.data);
  CollaborativeFilteringResult result{.train_ratings = static_cast<std::int64_t>(data.train.size()),
                                      .test_ratings = static_cast<std::int64_t>(data.test.size()),
                                      .scores = {}};
  auto score = [&](std::string name, const auto& predict) {
    result.scores.push_back({std::move(name), Rmse(predict, data.train), Rmse(predict, data.test)});
  };
  const double mean = MeanRating(data.train);
  score("global mean", [mean](std::int32_t, std::int32_t) { return mean; });
  const Baseline baseline = FitBaseline(data, options.baseline_lambda);
  score("baseline", baseline);
  score("item kNN", ItemKnn(data, baseline, options.knn_k, options.knn_shrinkage));
  score("matrix factorization", MatrixFactorization(data, options.factorization));
  FactorizationOptions wide = options.factorization;
  wide.rank = options.wide_rank;
  wide.lambda = options.wide_lambda;
  score("wide MF", MatrixFactorization(data, wide));
  wide.lambda = options.overfit_lambda;
  score("wide MF, lambda ~ 0", MatrixFactorization(data, wide));
  return result;
}

}  // namespace rml::examples

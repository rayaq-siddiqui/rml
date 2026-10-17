#ifndef EXAMPLES_COLLABORATIVE_FILTERING_COLLABORATIVE_FILTERING_H_
#define EXAMPLES_COLLABORATIVE_FILTERING_COLLABORATIVE_FILTERING_H_

// Collaborative filtering: predicting a user's rating of an item from the
// ratings of everyone else, with no features of either.
// https://rayaq.ca/ml-models/collaborative-filtering
//
// The ratings are synthetic so the noise floor is known: each user and item
// gets a bias and a hidden taste vector of length `rank`, and a rating is
// mu + b_u + c_i + p_u . q_i plus Gaussian noise. Only a small fraction of the
// matrix is observed, and a fifth of those ratings are held out.
//
// Four predictors, from least to most structure:
// - the global mean;
// - the baseline mu + b_u + c_i, with ridge-shrunk biases, which captures
//   generous users and popular items but not taste;
// - item-item nearest neighbours: the baseline plus a similarity-weighted
//   average of the user's residuals on the k items most like this one, with
//   similarity the cosine of two items' residual columns over their common
//   raters, shrunk toward zero when there are few of them;
// - matrix factorization, which learns the biases and a factor vector per
//   user and item jointly by alternating least squares: with the item side
//   fixed, each user's factors and bias are a small ridge regression on the
//   items they rated, solved exactly, and then the other way around.
//
// A factorization with four times the true rank shows why the ridge term
// matters: with 16 factors and about 30 ratings per user, nearly unpenalized
// least squares fits the training ratings well below the noise and the
// held-out ones worse than the global mean, while the penalized one loses
// little to the right rank.
//
// Over seeds 0 to 3 (400 users, 250 items, 15% observed, noise 0.3) the
// held-out RMSE is 1.20 to 1.33 for the global mean, 1.00 to 1.10 for the
// baseline, 0.74 to 0.81 for item kNN and 0.35 to 0.36 for the rank-4
// factorization. At rank 16 it is 0.43 to 0.45 with lambda 2 and 1.6 to 1.8
// with lambda 1e-3, whose training RMSE is 0.11 to 0.13.

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace rml::examples {

struct Rating {
  std::int32_t user = 0;
  std::int32_t item = 0;
  float value = 0;
};

struct RatingsOptions {
  std::int32_t users = 400;
  std::int32_t items = 250;
  std::int64_t rank = 4;
  float density = 0.15f;  // Fraction of (user, item) pairs observed.
  float noise = 0.3f;     // Standard deviation of the rating noise.
  float test_fraction = 0.2f;
  std::uint64_t seed = 0;
};

struct Ratings {
  std::int32_t users = 0;
  std::int32_t items = 0;
  std::vector<Rating> train;
  std::vector<Rating> test;
};

Ratings MakeRatings(const RatingsOptions& options);

// sqrt(mean((predicted - actual)^2)) over `ratings`, predicted by `predict`.
template <typename Predictor>
double Rmse(const Predictor& predict, const std::vector<Rating>& ratings) {
  double total = 0;
  for (const Rating& r : ratings) {
    const double error = predict(r.user, r.item) - r.value;
    total += error * error;
  }
  return std::sqrt(total / static_cast<double>(ratings.size()));
}

// mu + b_u + c_i, fitted by alternating ridge updates of the two bias
// vectors around the global mean.
struct Baseline {
  double mean = 0;
  std::vector<double> user_bias;
  std::vector<double> item_bias;

  double operator()(std::int32_t user, std::int32_t item) const;
};
Baseline FitBaseline(const Ratings& data, double lambda, int sweeps = 10);

// The baseline plus a neighbourhood correction from the k most similar
// items the user has rated.
class ItemKnn {
 public:
  ItemKnn(const Ratings& data, Baseline baseline, std::int64_t k, double shrinkage);

  double operator()(std::int32_t user, std::int32_t item) const;
  // Cosine similarity of two items' residuals, after shrinkage.
  double similarity(std::int32_t a, std::int32_t b) const;

 private:
  Baseline baseline_;
  std::int32_t items_;
  std::int64_t k_;
  std::vector<double> similarity_;  // items x items
  // Each user's rated items and their residuals from the baseline.
  std::vector<std::vector<std::pair<std::int32_t, double>>> user_residuals_;
};

struct FactorizationOptions {
  std::int64_t rank = 4;
  double lambda = 1;  // Ridge penalty on each factor vector and bias.
  int sweeps = 15;    // One sweep solves every user, then every item.
  std::uint64_t seed = 0;
};

// mu + b_u + c_i + p_u . q_i, fitted by alternating least squares.
class MatrixFactorization {
 public:
  MatrixFactorization(const Ratings& data, const FactorizationOptions& options);

  double operator()(std::int32_t user, std::int32_t item) const;
  // Training RMSE after each sweep.
  const std::vector<double>& sweep_rmse() const { return sweep_rmse_; }

 private:
  std::int64_t rank_;
  double mean_ = 0;
  // Row u is [p_u, b_u]; row i of item_ is [q_i, c_i].
  std::vector<double> user_;
  std::vector<double> item_;
  std::vector<double> sweep_rmse_;
};

struct CollaborativeFilteringOptions {
  RatingsOptions data;
  double baseline_lambda = 5;
  std::int64_t knn_k = 30;
  double knn_shrinkage = 10;
  FactorizationOptions factorization;
  // A factorization with four times the true rank, fitted once with
  // `wide_lambda` and once with almost no penalty.
  std::int64_t wide_rank = 16;
  double wide_lambda = 2;
  double overfit_lambda = 1e-3;
};

struct RecommenderScore {
  std::string name;
  double train_rmse = 0;
  double test_rmse = 0;
};

struct CollaborativeFilteringResult {
  std::int64_t train_ratings = 0;
  std::int64_t test_ratings = 0;
  // Global mean, baseline, item kNN, factorization, the wide factorization
  // and the wide one without regularization.
  std::vector<RecommenderScore> scores;
};

CollaborativeFilteringResult CompareRecommenders(const CollaborativeFilteringOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_COLLABORATIVE_FILTERING_COLLABORATIVE_FILTERING_H_

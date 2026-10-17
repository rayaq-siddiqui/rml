#include "examples/collaborative_filtering/collaborative_filtering.h"

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"

namespace rml::examples {
namespace {

TEST(MakeRatingsTest, ObservesTheRequestedFractionAndHoldsSomeOut) {
  const RatingsOptions options;
  const Ratings data = MakeRatings(options);
  const double pairs = static_cast<double>(options.users) * options.items;
  const auto observed = static_cast<double>(data.train.size() + data.test.size());
  EXPECT_NEAR(observed / pairs, options.density, 0.01);
  EXPECT_NEAR(static_cast<double>(data.test.size()) / observed, options.test_fraction, 0.02);
}

TEST(BaselineTest, RecoversExactlyAdditiveRatings) {
  // r = 3 + u + 2 i has no interaction, so unshrunk biases fit it exactly.
  Ratings data{.users = 3, .items = 3, .train = {}, .test = {}};
  for (std::int32_t u = 0; u < 3; ++u) {
    for (std::int32_t i = 0; i < 3; ++i) {
      if (u == i) continue;
      data.train.push_back({.user = u, .item = i, .value = static_cast<float>(3 + u + 2 * i)});
    }
  }
  const Baseline baseline = FitBaseline(data, /*lambda=*/0, /*sweeps=*/200);
  for (std::int32_t u = 0; u < 3; ++u) {
    for (std::int32_t i = 0; i < 3; ++i) EXPECT_NEAR(baseline(u, i), 3 + u + 2 * i, 1e-6);
  }
}

TEST(ItemKnnTest, SimilarityIsASymmetricShrunkCosine) {
  const Ratings data = MakeRatings({});
  const ItemKnn knn(data, FitBaseline(data, 5), 30, 10);
  for (std::int32_t a = 0; a < 20; ++a) {
    EXPECT_LT(knn.similarity(a, a), 1);
    EXPECT_GT(knn.similarity(a, a), 0.5);
    for (std::int32_t b = 0; b < 20; ++b) {
      EXPECT_DOUBLE_EQ(knn.similarity(a, b), knn.similarity(b, a));
      EXPECT_LE(knn.similarity(a, b), 1);
      EXPECT_GE(knn.similarity(a, b), -1);
    }
  }
}

TEST(MatrixFactorizationTest, AlternatingLeastSquaresReducesTheTrainingError) {
  const Ratings data = MakeRatings({});
  const MatrixFactorization mf(data, {});
  ASSERT_EQ(mf.sweep_rmse().size(), 15u);
  EXPECT_LT(mf.sweep_rmse().back(), 0.5 * mf.sweep_rmse().front());
  EXPECT_DOUBLE_EQ(mf.sweep_rmse().back(), Rmse(mf, data.train));
}

class CompareRecommendersTest : public testing::TestWithParam<std::uint64_t> {};

TEST_P(CompareRecommendersTest, MoreStructureFitsBetterUntilItOverfits) {
  CollaborativeFilteringOptions options;
  options.data.seed = GetParam();
  const CollaborativeFilteringResult result = CompareRecommenders(options);
  ASSERT_EQ(result.scores.size(), 6u);
  const RecommenderScore& mean = result.scores[0];
  const RecommenderScore& baseline = result.scores[1];
  const RecommenderScore& knn = result.scores[2];
  const RecommenderScore& mf = result.scores[3];
  const RecommenderScore& wide = result.scores[4];
  const RecommenderScore& overfit = result.scores[5];
  EXPECT_LT(baseline.test_rmse, mean.test_rmse);
  EXPECT_LT(knn.test_rmse, 0.85 * baseline.test_rmse);
  EXPECT_LT(mf.test_rmse, 0.6 * knn.test_rmse);
  // Within a third of the noise standard deviation.
  EXPECT_LT(mf.test_rmse, 1.33 * options.data.noise);
  // Extra rank costs a little when regularized and everything when not.
  EXPECT_LT(wide.test_rmse, 1.4 * mf.test_rmse);
  EXPECT_LT(overfit.train_rmse, wide.train_rmse);
  EXPECT_LT(overfit.train_rmse, options.data.noise / 2);
  EXPECT_GT(overfit.test_rmse, baseline.test_rmse);
}

INSTANTIATE_TEST_SUITE_P(Seeds, CompareRecommendersTest, testing::Values(0, 1, 2));

}  // namespace
}  // namespace rml::examples

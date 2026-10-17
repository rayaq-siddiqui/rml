#include "examples/causal_inference/causal_inference.h"

#include <cmath>
#include <cstddef>
#include <vector>

#include "gtest/gtest.h"

namespace rml::examples {
namespace {

TEST(MakeCausalSampleTest, ConfoundingSendsLargerX0ToTreatment) {
  CausalDataOptions options;
  options.units = 4000;
  const CausalSample observational = MakeCausalSample(options);
  double x0_sum[2] = {0, 0};
  double count[2] = {0, 0};
  for (std::size_t i = 0; i < observational.t.size(); ++i) {
    x0_sum[observational.t[i]] += observational.x[i][0];
    count[observational.t[i]] += 1;
  }
  EXPECT_GT(x0_sum[1] / count[1], x0_sum[0] / count[0] + 0.5);

  options.randomized = true;
  const CausalSample randomized = MakeCausalSample(options);
  for (const double e : randomized.true_propensity) EXPECT_EQ(e, 0.5);
}

TEST(FitTest, LinearIsExactOnNoiselessData) {
  const std::vector<std::vector<double>> x = {{0, 1}, {1, 0}, {2, 3}, {-1, 2}};
  std::vector<double> y;
  for (const auto& row : x) y.push_back(0.5 + 2 * row[0] - 3 * row[1]);
  const std::vector<double> w = FitLinear(x, y);
  ASSERT_EQ(w.size(), 3u);
  EXPECT_NEAR(w[0], 0.5, 1e-6);
  EXPECT_NEAR(w[1], 2, 1e-6);
  EXPECT_NEAR(w[2], -3, 1e-6);
}

TEST(FitTest, LogisticRecoversThePropensityModel) {
  CausalDataOptions options;
  options.units = 20000;
  const CausalSample sample = MakeCausalSample(options);
  const std::vector<double> w = FitLogistic(sample.x, sample.t);
  ASSERT_EQ(w.size(), 4u);
  EXPECT_NEAR(w[0], -0.2, 0.06);
  EXPECT_NEAR(w[1], options.confounding, 0.06);
  EXPECT_NEAR(w[2], 0.5, 0.06);
  EXPECT_NEAR(w[3], 0, 0.06);
}

TEST(EstimateAteTest, RegressionAndAipwAreExactForALinearNoiselessOutcome) {
  CausalDataOptions options;
  options.units = 500;
  options.nonlinearity = 0;
  options.noise = 0;
  const CausalSample sample = MakeCausalSample(options);
  // Each unit's effect is effect + x1, so the sample ATE is known exactly.
  double sample_ate = 0;
  for (const auto& x : sample.x) sample_ate += options.effect + x[1];
  sample_ate /= static_cast<double>(sample.x.size());
  EXPECT_NEAR(EstimateAte(sample, AteEstimator::kRegression), sample_ate, 1e-6);
  EXPECT_NEAR(EstimateAte(sample, AteEstimator::kAipw), sample_ate, 1e-6);
}

TEST(EstimateAteTest, DifferenceInMeansByHand) {
  CausalSample sample;
  sample.x = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  sample.t = {1, 0, 0};
  sample.y = {5, 1, 2};
  EXPECT_DOUBLE_EQ(EstimateAte(sample, AteEstimator::kDifferenceInMeans), 3.5);
}

TEST(CompareEstimatorsTest, WeightingRemovesConfoundingThatRegressionMisses) {
  CausalInferenceOptions options;
  options.replicates = 20;
  const CausalInferenceResult result = CompareEstimators(options);
  ASSERT_EQ(result.estimators.size(), 5u);
  const EstimatorScore& randomized = result.estimators[0];
  const EstimatorScore& naive = result.estimators[1];
  const EstimatorScore& regression = result.estimators[2];
  const EstimatorScore& ipw = result.estimators[3];
  const EstimatorScore& aipw = result.estimators[4];
  EXPECT_LT(std::abs(randomized.bias), 0.05);
  EXPECT_GT(naive.bias, 1);
  EXPECT_LT(regression.bias, -0.08);
  EXPECT_LT(std::abs(ipw.bias), 0.06);
  EXPECT_LT(std::abs(aipw.bias), 0.05);
  EXPECT_LT(aipw.standard_deviation, ipw.standard_deviation);
  EXPECT_LT(aipw.rmse, regression.rmse);
}

}  // namespace
}  // namespace rml::examples

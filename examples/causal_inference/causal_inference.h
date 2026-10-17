#ifndef EXAMPLES_CAUSAL_INFERENCE_CAUSAL_INFERENCE_H_
#define EXAMPLES_CAUSAL_INFERENCE_CAUSAL_INFERENCE_H_

// Causal inference: estimating an average treatment effect from
// observational data in which the treated and untreated differ.
// https://rayaq.ca/ml-models/causal-inference
//
// Each unit has covariates x, a binary treatment t and an outcome y. The
// average treatment effect is ATE = E[y(1) - y(0)], the mean difference
// between each unit's two potential outcomes, only one of which is ever
// seen. Here treatment is more likely for units with larger x0, which also
// raises the outcome, so x0 confounds the comparison. With no unmeasured
// confounders, four estimators:
// - difference in means of y between treated and untreated, unbiased only
//   when treatment is randomized;
// - regression adjustment: a linear outcome model per arm, averaging the
//   predicted difference over every unit; biased when the outcome is not
//   linear in x, because the arms cover different ranges of x0;
// - inverse propensity weighting (IPW): weight each treated unit by
//   1 / e(x) and each untreated one by 1 / (1 - e(x)), where the propensity
//   e(x) = P(t = 1 | x) comes from logistic regression, which reweights both
//   arms to the whole population; unbiased when e is right, but the weights
//   of rare units make it noisy;
// - augmented IPW (AIPW, doubly robust): the regression estimate plus an
//   IPW-weighted mean of each arm's residuals, consistent if either model
//   is right and less noisy than IPW.
//
// RESULTS (defaults, seed 0: 200 replicates of 8000 units, true ATE 2):
//
//   Estimator                         Mean    Bias     SD    RMSE
//   Difference in means, randomized  1.993  -0.007  0.059   0.060
//   Difference in means              4.182   2.182  0.056   2.183
//   Regression adjustment            1.878  -0.122  0.040   0.128
//   IPW                              1.999  -0.001  0.110   0.110
//   AIPW (doubly robust)             1.998  -0.002  0.084   0.084
//
// Confounding more than doubles the naive estimate. The linear outcome
// models miss the exp(x0) term and keep a bias of -0.12 that no amount of
// data removes, although they have the smallest spread. IPW removes the bias
// at nearly twice a randomized trial's spread, and AIPW keeps IPW's
// unbiasedness with a quarter less spread, the lowest RMSE of the
// observational estimators. Seeds 1 to 3 agree to within 0.02.

#include <cstdint>
#include <string>
#include <vector>

namespace rml::examples {

struct CausalDataOptions {
  std::int64_t units = 8000;
  std::int64_t covariates = 3;
  double effect = 2;          // The ATE; the effect also varies with x1.
  double confounding = 1.2;   // Weight of x0 in the treatment logit.
  double nonlinearity = 1.5;  // Weight of exp(x0) / 2 in the outcome.
  double noise = 1;           // Outcome noise standard deviation.
  bool randomized = false;    // Treatment by a fair coin instead.
  std::uint64_t seed = 0;
};

struct CausalSample {
  std::vector<std::vector<double>> x;
  std::vector<int> t;
  std::vector<double> y;
  std::vector<double> true_propensity;
};

CausalSample MakeCausalSample(const CausalDataOptions& options);

// Least squares of y on [1, x], then logistic regression of t on [1, x];
// both return the intercept first.
std::vector<double> FitLinear(const std::vector<std::vector<double>>& x,
                              const std::vector<double>& y);
std::vector<double> FitLogistic(const std::vector<std::vector<double>>& x,
                                const std::vector<int>& t);

enum class AteEstimator { kDifferenceInMeans, kRegression, kIpw, kAipw };

double EstimateAte(const CausalSample& sample, AteEstimator estimator);

struct CausalInferenceOptions {
  CausalDataOptions data;
  std::int64_t replicates = 200;
};

struct EstimatorScore {
  std::string name;
  double mean = 0;
  double bias = 0;
  double standard_deviation = 0;
  double rmse = 0;
};

struct CausalInferenceResult {
  // Mean |e(x) - 0.5| * 2 over units, 0 for a coin and 1 for certainty.
  double propensity_spread = 0;
  std::vector<EstimatorScore> estimators;
};

// Draws `replicates` observational samples and one randomized sample per
// replicate, and scores each estimator against the true ATE.
CausalInferenceResult CompareEstimators(const CausalInferenceOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_CAUSAL_INFERENCE_CAUSAL_INFERENCE_H_

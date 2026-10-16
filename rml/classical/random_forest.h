#ifndef RML_CLASSICAL_RANDOM_FOREST_H_
#define RML_CLASSICAL_RANDOM_FOREST_H_

// Random forests: averages of decorrelated decision trees.
// https://rayaq.ca/ml-models/random-forests
//
// A single deep tree has low bias but high variance: small changes to the
// data reshape it. Averaging many trees cuts the variance, but only if their
// errors are not all the same. A forest decorrelates its trees two ways:
// each tree trains on a bootstrap sample (n rows drawn with replacement) and
// each split considers only a random subset of the features (sqrt(d) by
// default for classification, all of them for regression).
//
// Tree t draws from Generator(seed, t), so the forest is the same for a
// given seed regardless of how many threads grow it. The classifier averages
// the trees' class probabilities; the regressor averages their predictions.

#include <cstdint>
#include <vector>

#include "rml/classical/decision_tree.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::classical {

class RandomForestClassifier {
 public:
  struct Options {
    int num_trees = 100;
    SplitCriterion criterion = SplitCriterion::kGini;
    TreeLimits limits = {-1, 2, 1, 0, FeatureSubset::kSqrt};
    bool bootstrap = true;
    std::uint64_t seed = 0;
  };

  RandomForestClassifier() = default;
  explicit RandomForestClassifier(const Options& options) : options_(options) {}

  // x is f32 [n, d], y i32 [n].
  Status Fit(const Tensor& x, const Tensor& y);
  // f32 [m, K]: the trees' mean class probabilities.
  Tensor PredictProba(const Tensor& x) const;
  Tensor Predict(const Tensor& x) const;

  int num_classes() const { return num_classes_; }
  // f32 [d]: the mean of the trees' normalized importances.
  Tensor feature_importances() const;
  const std::vector<internal::Tree>& trees() const { return trees_; }

 private:
  Options options_;
  std::vector<internal::Tree> trees_;
  std::int64_t num_features_ = 0;
  int num_classes_ = 0;
};

class RandomForestRegressor {
 public:
  struct Options {
    int num_trees = 100;
    TreeLimits limits;
    bool bootstrap = true;
    std::uint64_t seed = 0;
  };

  RandomForestRegressor() = default;
  explicit RandomForestRegressor(const Options& options) : options_(options) {}

  // x is f32 [n, d], y f32 [n].
  Status Fit(const Tensor& x, const Tensor& y);
  // f32 [m]: the trees' mean prediction.
  Tensor Predict(const Tensor& x) const;

  Tensor feature_importances() const;
  const std::vector<internal::Tree>& trees() const { return trees_; }

 private:
  Options options_;
  std::vector<internal::Tree> trees_;
  std::int64_t num_features_ = 0;
};

}  // namespace rml::classical

#endif  // RML_CLASSICAL_RANDOM_FOREST_H_

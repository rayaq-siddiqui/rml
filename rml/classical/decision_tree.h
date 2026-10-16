#ifndef RML_CLASSICAL_DECISION_TREE_H_
#define RML_CLASSICAL_DECISION_TREE_H_

// CART decision trees for classification and regression.
// https://rayaq.ca/ml-models/decision-trees
//
// A tree splits the feature space with axis-aligned questions "is x_j <= t?"
// and predicts with the training samples that land in the same leaf: their
// class frequencies, or their mean target. It is grown greedily from the
// root: at each node every candidate feature is sorted once and swept left to
// right, and the split that most lowers the sample-weighted impurity of the
// two children wins. Thresholds sit halfway between consecutive distinct
// values.
//
// Impurity is Gini (1 - sum p_k^2) or entropy (-sum p_k log2 p_k) for
// classes and variance for regression. A node becomes a leaf when it is
// pure, too small to split, or at max_depth. A split may lower the impurity
// by zero: XOR-like data needs such a first split before later ones pay off.
//
// With feature subsampling (random forests) each node draws its candidate
// features at random; features that are constant within the node do not
// count toward the limit.

#include <cstdint>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"
#include "rml/random/philox.h"

namespace rml::classical {

enum class SplitCriterion { kGini, kEntropy };

enum class FeatureSubset { kAll, kSqrt, kLog2 };

struct TreeLimits {
  int max_depth = -1;  // -1: unlimited
  int min_samples_split = 2;
  int min_samples_leaf = 1;
  // Features considered per split: `max_features` when positive, otherwise
  // set by `feature_subset`.
  int max_features = 0;
  FeatureSubset feature_subset = FeatureSubset::kAll;
};

namespace internal {

enum class Impurity { kGini, kEntropy, kVariance };

struct TreeNode {
  std::int32_t feature = -1;  // -1 marks a leaf
  double threshold = 0;
  std::int32_t left = -1;
  std::int32_t right = -1;
  std::int64_t num_samples = 0;
  double impurity = 0;
  // Class frequencies, or the single mean target.
  std::vector<double> value;
};

struct Tree {
  std::vector<TreeNode> nodes;  // nodes[0] is the root
  // Total weighted impurity decrease per feature, not normalized.
  std::vector<double> importances;
  int depth = 0;
  int num_leaves = 0;
};

// The number of features each split considers among `num_features`.
int FeaturesPerSplit(const TreeLimits& limits, std::int64_t num_features);

// Grows a tree on x's rows `rows`, which may repeat (bootstrap samples).
// `y` holds class labels for kGini / kEntropy, with `num_classes` > 0, or
// targets for kVariance. `gen` is only drawn from when features are
// subsampled.
Tree GrowTree(const linalg::Matrix& x, const std::vector<double>& y, int num_classes,
              std::vector<std::int64_t> rows, Impurity impurity, const TreeLimits& limits,
              random::Generator& gen);

// The leaf value for row `row` of `x`.
const std::vector<double>& TreeLeafValue(const Tree& tree, const linalg::Matrix& x,
                                         std::int64_t row);

// `importances` normalized to sum to 1 (all zero for a single leaf).
Tensor NormalizedImportances(const std::vector<double>& importances);

}  // namespace internal

class DecisionTreeClassifier {
 public:
  struct Options {
    SplitCriterion criterion = SplitCriterion::kGini;
    TreeLimits limits;
    std::uint64_t seed = 0;  // for feature subsampling
  };

  DecisionTreeClassifier() = default;
  explicit DecisionTreeClassifier(const Options& options) : options_(options) {}

  // x is f32 [n, d], y i32 [n].
  Status Fit(const Tensor& x, const Tensor& y);
  // f32 [m, K]: the class frequencies of each query's leaf.
  Tensor PredictProba(const Tensor& x) const;
  // i32 [m]; ties go to the smallest label.
  Tensor Predict(const Tensor& x) const;

  int depth() const { return tree_.depth; }
  int num_leaves() const { return tree_.num_leaves; }
  int num_classes() const { return num_classes_; }
  // f32 [d], summing to 1: each feature's share of the impurity decrease.
  Tensor feature_importances() const;
  const internal::Tree& tree() const { return tree_; }

 private:
  Options options_;
  internal::Tree tree_;
  std::int64_t num_features_ = 0;
  int num_classes_ = 0;
};

class DecisionTreeRegressor {
 public:
  struct Options {
    TreeLimits limits;
    std::uint64_t seed = 0;
  };

  DecisionTreeRegressor() = default;
  explicit DecisionTreeRegressor(const Options& options) : options_(options) {}

  // x is f32 [n, d], y f32 [n].
  Status Fit(const Tensor& x, const Tensor& y);
  // f32 [m]: the mean target of each query's leaf.
  Tensor Predict(const Tensor& x) const;

  int depth() const { return tree_.depth; }
  int num_leaves() const { return tree_.num_leaves; }
  Tensor feature_importances() const;
  const internal::Tree& tree() const { return tree_; }

 private:
  Options options_;
  internal::Tree tree_;
  std::int64_t num_features_ = 0;
};

}  // namespace rml::classical

#endif  // RML_CLASSICAL_DECISION_TREE_H_

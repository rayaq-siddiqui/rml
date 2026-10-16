#include "rml/classical/decision_tree.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "rml/classical/common.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"
#include "rml/random/philox.h"

namespace rml::classical {
namespace internal {
namespace {

// Sufficient statistics of a set of samples: class counts, or the sum and sum
// of squares of the targets.
struct Stats {
  std::vector<double> counts;
  double n = 0;
  double sum = 0;
  double sum_sq = 0;

  void Add(double y, int num_classes, double sign) {
    n += sign;
    if (num_classes > 0) {
      counts[static_cast<std::size_t>(y)] += sign;
    } else {
      sum += sign * y;
      sum_sq += sign * y * y;
    }
  }
};

double ImpurityOf(const Stats& s, Impurity impurity) {
  switch (impurity) {
    case Impurity::kGini: {
      double sum_p2 = 0;
      for (double c : s.counts) sum_p2 += (c / s.n) * (c / s.n);
      return 1 - sum_p2;
    }
    case Impurity::kEntropy: {
      double h = 0;
      for (double c : s.counts) {
        if (c > 0) h -= (c / s.n) * std::log2(c / s.n);
      }
      return h;
    }
    case Impurity::kVariance: {
      const double mean = s.sum / s.n;
      return std::max(0.0, s.sum_sq / s.n - mean * mean);
    }
  }
  return 0;
}

struct Split {
  std::int32_t feature = -1;
  double threshold = 0;
  double children_impurity = 0;  // sample-weighted sum
  double left_impurity = 0;
  double right_impurity = 0;
};

class TreeGrower {
 public:
  TreeGrower(const linalg::Matrix& x, const std::vector<double>& y, int num_classes,
             Impurity impurity, const TreeLimits& limits, random::Generator& gen)
      : x_(x),
        y_(y),
        num_classes_(num_classes),
        impurity_(impurity),
        limits_(limits),
        gen_(gen),
        features_per_split_(FeaturesPerSplit(limits, x.cols())) {
    features_.resize(static_cast<std::size_t>(x.cols()));
    for (std::size_t j = 0; j < features_.size(); ++j) features_[j] = static_cast<std::int32_t>(j);
    tree_.importances.assign(features_.size(), 0);
  }

  Tree Grow(std::vector<std::int64_t> rows) {
    rows_ = std::move(rows);
    Build(0, rows_.size(), 0, NodeImpurity(0, rows_.size()));
    return std::move(tree_);
  }

 private:
  Stats Empty() const {
    Stats s;
    s.counts.assign(static_cast<std::size_t>(num_classes_), 0);
    return s;
  }

  Stats StatsOf(std::size_t begin, std::size_t end) const {
    Stats s = Empty();
    for (std::size_t i = begin; i < end; ++i)
      s.Add(y_[static_cast<std::size_t>(rows_[i])], num_classes_, 1);
    return s;
  }

  // Variance by two passes, so a constant node is exactly pure.
  double NodeImpurity(std::size_t begin, std::size_t end) const {
    if (impurity_ != Impurity::kVariance) return ImpurityOf(StatsOf(begin, end), impurity_);
    double mean = 0;
    for (std::size_t i = begin; i < end; ++i) mean += y_[static_cast<std::size_t>(rows_[i])];
    mean /= static_cast<double>(end - begin);
    double var = 0;
    for (std::size_t i = begin; i < end; ++i) {
      const double diff = y_[static_cast<std::size_t>(rows_[i])] - mean;
      var += diff * diff;
    }
    return var / static_cast<double>(end - begin);
  }

  std::vector<double> LeafValue(const Stats& s) const {
    if (num_classes_ == 0) return {s.sum / s.n};
    std::vector<double> value(s.counts);
    for (double& v : value) v /= s.n;
    return value;
  }

  // The best split of rows_[begin, end) on `feature`, if it beats `best`.
  // Returns false when the feature is constant within the node.
  bool TryFeature(std::int32_t feature, std::size_t begin, std::size_t end, const Stats& total,
                  Split& best) {
    sorted_.clear();
    for (std::size_t i = begin; i < end; ++i) sorted_.emplace_back(x_(rows_[i], feature), rows_[i]);
    std::sort(sorted_.begin(), sorted_.end());
    if (sorted_.front().first == sorted_.back().first) return false;

    const std::size_t n = sorted_.size();
    const auto min_leaf = static_cast<std::size_t>(limits_.min_samples_leaf);
    Stats left = Empty();
    Stats right = total;
    for (std::size_t i = 0; i + 1 < n; ++i) {
      const double target = y_[static_cast<std::size_t>(sorted_[i].second)];
      left.Add(target, num_classes_, 1);
      right.Add(target, num_classes_, -1);
      const double a = sorted_[i].first;
      const double b = sorted_[i + 1].first;
      if (a == b || i + 1 < min_leaf || n - i - 1 < min_leaf) continue;
      const double left_impurity = ImpurityOf(left, impurity_);
      const double right_impurity = ImpurityOf(right, impurity_);
      const double weighted = left.n * left_impurity + right.n * right_impurity;
      if (best.feature < 0 || weighted < best.children_impurity) {
        double threshold = a + (b - a) / 2;
        if (threshold >= b) threshold = a;
        best = {feature, threshold, weighted, left_impurity, right_impurity};
      }
    }
    return true;
  }

  Split FindSplit(std::size_t begin, std::size_t end) {
    const Stats total = StatsOf(begin, end);
    Split best;
    const auto d = static_cast<std::int64_t>(features_.size());
    if (features_per_split_ >= d) {
      for (std::int32_t f : features_) TryFeature(f, begin, end, total, best);
      return best;
    }
    // Draw features without replacement (Fisher-Yates) until enough
    // non-constant ones have been tried.
    int tried = 0;
    for (std::int64_t j = 0; j < d && tried < features_per_split_; ++j) {
      const auto pick =
          j + static_cast<std::int64_t>(gen_.UniformInt(static_cast<std::uint64_t>(d - j)));
      std::swap(features_[static_cast<std::size_t>(j)], features_[static_cast<std::size_t>(pick)]);
      if (TryFeature(features_[static_cast<std::size_t>(j)], begin, end, total, best)) ++tried;
    }
    return best;
  }

  std::int32_t Build(std::size_t begin, std::size_t end, int depth, double impurity) {
    const auto index = static_cast<std::int32_t>(tree_.nodes.size());
    tree_.nodes.emplace_back();
    const auto n = static_cast<std::int64_t>(end - begin);
    tree_.depth = std::max(tree_.depth, depth);
    {
      TreeNode& node = tree_.nodes.back();
      node.num_samples = n;
      node.impurity = impurity;
      node.value = LeafValue(StatsOf(begin, end));
    }
    const bool leaf = (limits_.max_depth >= 0 && depth >= limits_.max_depth) ||
                      n < limits_.min_samples_split || n < 2 * limits_.min_samples_leaf ||
                      impurity <= 1e-12;
    const Split split = leaf ? Split{} : FindSplit(begin, end);
    if (split.feature < 0) {
      ++tree_.num_leaves;
      return index;
    }
    const auto middle =
        static_cast<std::size_t>(std::partition(rows_.begin() + static_cast<std::ptrdiff_t>(begin),
                                                rows_.begin() + static_cast<std::ptrdiff_t>(end),
                                                [&](std::int64_t row) {
                                                  return x_(row, split.feature) <= split.threshold;
                                                }) -
                                 rows_.begin());
    tree_.importances[static_cast<std::size_t>(split.feature)] +=
        static_cast<double>(n) * impurity - split.children_impurity;
    // The sweep's variance came from running sums; recompute it exactly.
    const bool exact = impurity_ == Impurity::kVariance;
    const double left_impurity = exact ? NodeImpurity(begin, middle) : split.left_impurity;
    const double right_impurity = exact ? NodeImpurity(middle, end) : split.right_impurity;
    const std::int32_t left = Build(begin, middle, depth + 1, left_impurity);
    const std::int32_t right = Build(middle, end, depth + 1, right_impurity);
    TreeNode& node = tree_.nodes[static_cast<std::size_t>(index)];
    node.feature = split.feature;
    node.threshold = split.threshold;
    node.left = left;
    node.right = right;
    return index;
  }

  const linalg::Matrix& x_;
  const std::vector<double>& y_;
  int num_classes_;
  Impurity impurity_;
  TreeLimits limits_;
  random::Generator& gen_;
  int features_per_split_;
  std::vector<std::int32_t> features_;
  std::vector<std::int64_t> rows_;
  std::vector<std::pair<double, std::int64_t>> sorted_;
  Tree tree_;
};

}  // namespace

int FeaturesPerSplit(const TreeLimits& limits, std::int64_t num_features) {
  const auto d = static_cast<double>(num_features);
  std::int64_t k = num_features;
  if (limits.max_features > 0) {
    k = limits.max_features;
  } else if (limits.feature_subset == FeatureSubset::kSqrt) {
    k = static_cast<std::int64_t>(std::sqrt(d));
  } else if (limits.feature_subset == FeatureSubset::kLog2) {
    k = static_cast<std::int64_t>(std::log2(d));
  }
  return static_cast<int>(std::clamp<std::int64_t>(k, 1, num_features));
}

Tree GrowTree(const linalg::Matrix& x, const std::vector<double>& y, int num_classes,
              std::vector<std::int64_t> rows, Impurity impurity, const TreeLimits& limits,
              random::Generator& gen) {
  RML_CHECK(!rows.empty(), "a tree needs at least one sample");
  RML_CHECK(limits.min_samples_split >= 2 && limits.min_samples_leaf >= 1,
            "min_samples_split must be >= 2 and min_samples_leaf >= 1");
  RML_CHECK((num_classes > 0) == (impurity != Impurity::kVariance),
            "class impurities need num_classes > 0, variance needs 0");
  return TreeGrower(x, y, num_classes, impurity, limits, gen).Grow(std::move(rows));
}

const std::vector<double>& TreeLeafValue(const Tree& tree, const linalg::Matrix& x,
                                         std::int64_t row) {
  const TreeNode* node = &tree.nodes[0];
  while (node->feature >= 0) {
    const std::int32_t next = x(row, node->feature) <= node->threshold ? node->left : node->right;
    node = &tree.nodes[static_cast<std::size_t>(next)];
  }
  return node->value;
}

Tensor NormalizedImportances(const std::vector<double>& importances) {
  double total = 0;
  for (double v : importances) total += v;
  std::vector<double> out(importances);
  if (total > 0) {
    for (double& v : out) v /= total;
  }
  return VectorTensor(out);
}

}  // namespace internal

namespace {

std::vector<std::int64_t> AllRows(std::int64_t n) {
  std::vector<std::int64_t> rows(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) rows[static_cast<std::size_t>(i)] = i;
  return rows;
}

}  // namespace

Status DecisionTreeClassifier::Fit(const Tensor& x, const Tensor& y) {
  const linalg::Matrix data = internal::Features(x);
  const std::vector<std::int32_t> labels = internal::ClassLabels(y, data.rows());
  num_classes_ = internal::NumClasses(labels);
  num_features_ = data.cols();
  const std::vector<double> targets(labels.begin(), labels.end());
  random::Generator gen(options_.seed);
  const internal::Impurity impurity = options_.criterion == SplitCriterion::kGini
                                          ? internal::Impurity::kGini
                                          : internal::Impurity::kEntropy;
  tree_ = internal::GrowTree(data, targets, num_classes_, AllRows(data.rows()), impurity,
                             options_.limits, gen);
  return OkStatus();
}

Tensor DecisionTreeClassifier::PredictProba(const Tensor& x) const {
  RML_CHECK(!tree_.nodes.empty(), "PredictProba called before Fit");
  const linalg::Matrix data = internal::Features(x, num_features_);
  Tensor out = Tensor::Empty(Shape{data.rows(), num_classes_});
  float* p = out.data<float>();
  for (std::int64_t i = 0; i < data.rows(); ++i) {
    const std::vector<double>& value = internal::TreeLeafValue(tree_, data, i);
    for (int c = 0; c < num_classes_; ++c) {
      p[i * num_classes_ + c] = static_cast<float>(value[static_cast<std::size_t>(c)]);
    }
  }
  return out;
}

Tensor DecisionTreeClassifier::Predict(const Tensor& x) const {
  return internal::ArgMaxRows(linalg::Matrix::FromTensor(PredictProba(x)));
}

Tensor DecisionTreeClassifier::feature_importances() const {
  return internal::NormalizedImportances(tree_.importances);
}

Status DecisionTreeRegressor::Fit(const Tensor& x, const Tensor& y) {
  const linalg::Matrix data = internal::Features(x);
  const std::vector<double> targets = internal::Targets(y, data.rows());
  num_features_ = data.cols();
  random::Generator gen(options_.seed);
  tree_ = internal::GrowTree(data, targets, 0, AllRows(data.rows()), internal::Impurity::kVariance,
                             options_.limits, gen);
  return OkStatus();
}

Tensor DecisionTreeRegressor::Predict(const Tensor& x) const {
  RML_CHECK(!tree_.nodes.empty(), "Predict called before Fit");
  const linalg::Matrix data = internal::Features(x, num_features_);
  std::vector<double> out(static_cast<std::size_t>(data.rows()));
  for (std::int64_t i = 0; i < data.rows(); ++i) {
    out[static_cast<std::size_t>(i)] = internal::TreeLeafValue(tree_, data, i)[0];
  }
  return internal::VectorTensor(out);
}

Tensor DecisionTreeRegressor::feature_importances() const {
  return internal::NormalizedImportances(tree_.importances);
}

}  // namespace rml::classical

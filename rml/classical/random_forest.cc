#include "rml/classical/random_forest.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "rml/classical/common.h"
#include "rml/classical/decision_tree.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/core/thread_pool.h"
#include "rml/linalg/matrix.h"
#include "rml/random/philox.h"

namespace rml::classical {
namespace {

std::vector<internal::Tree> GrowForest(const linalg::Matrix& x, const std::vector<double>& y,
                                       int num_classes, internal::Impurity impurity,
                                       const TreeLimits& limits, int num_trees, bool bootstrap,
                                       std::uint64_t seed) {
  RML_CHECK(num_trees > 0, "a forest needs at least one tree");
  const std::int64_t n = x.rows();
  std::vector<internal::Tree> trees(static_cast<std::size_t>(num_trees));
  ParallelFor(0, num_trees, 1, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t t = begin; t < end; ++t) {
      random::Generator gen(seed, static_cast<std::uint64_t>(t));
      std::vector<std::int64_t> rows(static_cast<std::size_t>(n));
      for (std::int64_t i = 0; i < n; ++i) {
        rows[static_cast<std::size_t>(i)] =
            bootstrap ? static_cast<std::int64_t>(gen.UniformInt(static_cast<std::uint64_t>(n)))
                      : i;
      }
      trees[static_cast<std::size_t>(t)] =
          internal::GrowTree(x, y, num_classes, std::move(rows), impurity, limits, gen);
    }
  });
  return trees;
}

Tensor MeanImportances(const std::vector<internal::Tree>& trees, std::int64_t num_features) {
  std::vector<double> mean(static_cast<std::size_t>(num_features));
  for (const internal::Tree& tree : trees) {
    double total = 0;
    for (double v : tree.importances) total += v;
    if (total == 0) continue;
    for (std::size_t j = 0; j < mean.size(); ++j) mean[j] += tree.importances[j] / total;
  }
  for (double& v : mean) v /= static_cast<double>(trees.size());
  return internal::VectorTensor(mean);
}

}  // namespace

Status RandomForestClassifier::Fit(const Tensor& x, const Tensor& y) {
  const linalg::Matrix data = internal::Features(x);
  const std::vector<std::int32_t> labels = internal::ClassLabels(y, data.rows());
  num_classes_ = internal::NumClasses(labels);
  num_features_ = data.cols();
  const internal::Impurity impurity = options_.criterion == SplitCriterion::kGini
                                          ? internal::Impurity::kGini
                                          : internal::Impurity::kEntropy;
  trees_ =
      GrowForest(data, std::vector<double>(labels.begin(), labels.end()), num_classes_, impurity,
                 options_.limits, options_.num_trees, options_.bootstrap, options_.seed);
  return OkStatus();
}

Tensor RandomForestClassifier::PredictProba(const Tensor& x) const {
  RML_CHECK(!trees_.empty(), "PredictProba called before Fit");
  const linalg::Matrix data = internal::Features(x, num_features_);
  const std::int64_t k = num_classes_;
  Tensor out = Tensor::Zeros(Shape{data.rows(), k});
  float* p = out.data<float>();
  const auto num_trees = static_cast<double>(trees_.size());
  ParallelFor(0, data.rows(), 16, [&](std::int64_t begin, std::int64_t end) {
    std::vector<double> sum(static_cast<std::size_t>(k));
    for (std::int64_t i = begin; i < end; ++i) {
      std::fill(sum.begin(), sum.end(), 0.0);
      for (const internal::Tree& tree : trees_) {
        const std::vector<double>& value = internal::TreeLeafValue(tree, data, i);
        for (std::size_t c = 0; c < value.size(); ++c) sum[c] += value[c];
      }
      for (std::int64_t c = 0; c < k; ++c) {
        p[i * k + c] = static_cast<float>(sum[static_cast<std::size_t>(c)] / num_trees);
      }
    }
  });
  return out;
}

Tensor RandomForestClassifier::Predict(const Tensor& x) const {
  return internal::ArgMaxRows(linalg::Matrix::FromTensor(PredictProba(x)));
}

Tensor RandomForestClassifier::feature_importances() const {
  return MeanImportances(trees_, num_features_);
}

Status RandomForestRegressor::Fit(const Tensor& x, const Tensor& y) {
  const linalg::Matrix data = internal::Features(x);
  num_features_ = data.cols();
  trees_ = GrowForest(data, internal::Targets(y, data.rows()), 0, internal::Impurity::kVariance,
                      options_.limits, options_.num_trees, options_.bootstrap, options_.seed);
  return OkStatus();
}

Tensor RandomForestRegressor::Predict(const Tensor& x) const {
  RML_CHECK(!trees_.empty(), "Predict called before Fit");
  const linalg::Matrix data = internal::Features(x, num_features_);
  std::vector<double> out(static_cast<std::size_t>(data.rows()));
  ParallelFor(0, data.rows(), 16, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; ++i) {
      double sum = 0;
      for (const internal::Tree& tree : trees_) sum += internal::TreeLeafValue(tree, data, i)[0];
      out[static_cast<std::size_t>(i)] = sum / static_cast<double>(trees_.size());
    }
  });
  return internal::VectorTensor(out);
}

Tensor RandomForestRegressor::feature_importances() const {
  return MeanImportances(trees_, num_features_);
}

}  // namespace rml::classical

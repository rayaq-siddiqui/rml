#include "rml/classical/random_forest.h"

#include <cmath>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/classical/decision_tree.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::classical {
namespace {

struct Dataset {
  Tensor x;
  Tensor y;
};

// Two overlapping classes split by a curved boundary, with 15% label noise.
Dataset NoisyClasses(std::int64_t n, std::uint64_t seed) {
  random::Generator gen(seed);
  Tensor x = random::Normal(Shape{n, 4}, gen);
  std::vector<std::int32_t> labels;
  for (std::int64_t i = 0; i < n; ++i) {
    const float a = x.At<float>({i, 0});
    const float b = x.At<float>({i, 1});
    std::int32_t label = a * a + b > 0.5f ? 1 : 0;
    if (gen.NextDouble() < 0.15) label = 1 - label;
    labels.push_back(label);
  }
  return {x, Tensor::FromValues<std::int32_t>(Shape{n}, labels)};
}

double Accuracy(const Tensor& pred, const Tensor& y) {
  std::int64_t correct = 0;
  for (std::int64_t i = 0; i < y.numel(); ++i) {
    correct += pred.data<std::int32_t>()[i] == y.data<std::int32_t>()[i] ? 1 : 0;
  }
  return static_cast<double>(correct) / static_cast<double>(y.numel());
}

TEST(RandomForestClassifierTest, BeatsASingleTreeOnNoisyData) {
  const Dataset train = NoisyClasses(400, 1);
  const Dataset test = NoisyClasses(1000, 2);
  DecisionTreeClassifier tree;
  ASSERT_TRUE(tree.Fit(train.x, train.y).ok());
  RandomForestClassifier forest;
  ASSERT_TRUE(forest.Fit(train.x, train.y).ok());
  const double tree_accuracy = Accuracy(tree.Predict(test.x), test.y);
  const double forest_accuracy = Accuracy(forest.Predict(test.x), test.y);
  EXPECT_GT(forest_accuracy, tree_accuracy + 0.03);
  EXPECT_GT(forest_accuracy, 0.75);

  const Tensor proba = forest.PredictProba(test.x);
  for (std::int64_t i = 0; i < 10; ++i) {
    EXPECT_NEAR(proba.At<float>({i, 0}) + proba.At<float>({i, 1}), 1, 1e-5);
  }
  const Tensor importances = forest.feature_importances();
  EXPECT_GT(importances.data<float>()[0] + importances.data<float>()[1], 0.6);
  EXPECT_NEAR(SumAll(importances), 1, 1e-5);
}

TEST(RandomForestClassifierTest, SameSeedSameForest) {
  const Dataset train = NoisyClasses(200, 3);
  RandomForestClassifier::Options options;
  options.num_trees = 20;
  options.seed = 7;
  RandomForestClassifier a(options);
  RandomForestClassifier b(options);
  ASSERT_TRUE(a.Fit(train.x, train.y).ok());
  ASSERT_TRUE(b.Fit(train.x, train.y).ok());
  EXPECT_TRUE(AllClose(a.PredictProba(train.x), b.PredictProba(train.x), 0, 0));
  options.seed = 8;
  RandomForestClassifier c(options);
  ASSERT_TRUE(c.Fit(train.x, train.y).ok());
  EXPECT_FALSE(AllClose(a.PredictProba(train.x), c.PredictProba(train.x), 0, 0));
}

TEST(RandomForestClassifierTest, OneTreeWithoutRandomnessIsADecisionTree) {
  const Dataset train = NoisyClasses(150, 4);
  RandomForestClassifier::Options options;
  options.num_trees = 1;
  options.bootstrap = false;
  options.limits.feature_subset = FeatureSubset::kAll;
  RandomForestClassifier forest(options);
  DecisionTreeClassifier tree;
  ASSERT_TRUE(forest.Fit(train.x, train.y).ok());
  ASSERT_TRUE(tree.Fit(train.x, train.y).ok());
  const Dataset test = NoisyClasses(100, 5);
  EXPECT_TRUE(AllClose(forest.PredictProba(test.x), tree.PredictProba(test.x), 0, 0));
}

TEST(RandomForestRegressorTest, AveragingLowersTestError) {
  random::Generator gen(6);
  auto make = [&](std::int64_t n) {
    Tensor x = random::Uniform(Shape{n, 1}, gen, -3, 3);
    std::vector<float> y;
    for (std::int64_t i = 0; i < n; ++i) {
      y.push_back(std::sin(x.At<float>({i, 0})) + 0.3f * gen.NextNormal());
    }
    return Dataset{x, Tensor::FromValues<float>(Shape{n}, y)};
  };
  const Dataset train = make(300);
  const Dataset test = make(500);
  auto mse = [&](const Tensor& pred) {
    double s = 0;
    for (std::int64_t i = 0; i < test.y.numel(); ++i) {
      const double truth = std::sin(test.x.At<float>({i, 0}));
      s += (pred.data<float>()[i] - truth) * (pred.data<float>()[i] - truth);
    }
    return s / static_cast<double>(test.y.numel());
  };
  DecisionTreeRegressor tree;
  ASSERT_TRUE(tree.Fit(train.x, train.y).ok());
  RandomForestRegressor::Options options;
  options.num_trees = 50;
  RandomForestRegressor forest(options);
  ASSERT_TRUE(forest.Fit(train.x, train.y).ok());
  const double tree_mse = mse(tree.Predict(test.x));
  const double forest_mse = mse(forest.Predict(test.x));
  EXPECT_LT(forest_mse, 0.6 * tree_mse);
}

}  // namespace
}  // namespace rml::classical

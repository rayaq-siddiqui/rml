#include "rml/classical/decision_tree.h"

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::classical {
namespace {

Tensor Labels(const std::vector<std::int32_t>& v) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(v.size())}, v);
}

std::vector<std::int32_t> ToVector(const Tensor& t) {
  return {t.data<std::int32_t>(), t.data<std::int32_t>() + t.numel()};
}

TEST(DecisionTreeClassifierTest, SplitsHalfwayBetweenClasses) {
  const Tensor x = Tensor::FromValues(Shape{6, 1}, {1, 2, 3, 10, 11, 12});
  DecisionTreeClassifier tree;
  ASSERT_TRUE(tree.Fit(x, Labels({0, 0, 0, 1, 1, 1})).ok());
  EXPECT_EQ(tree.depth(), 1);
  EXPECT_EQ(tree.num_leaves(), 2);
  EXPECT_DOUBLE_EQ(tree.tree().nodes[0].threshold, 6.5);
  EXPECT_DOUBLE_EQ(tree.tree().nodes[0].impurity, 0.5);
  const Tensor queries = Tensor::FromValues(Shape{3, 1}, {6.4f, 6.6f, -100});
  EXPECT_EQ(ToVector(tree.Predict(queries)), (std::vector<std::int32_t>{0, 1, 0}));
}

TEST(DecisionTreeClassifierTest, LearnsXorThroughAZeroGainSplit) {
  const Tensor x = Tensor::FromValues(Shape{4, 2}, {0, 0, 0, 1, 1, 0, 1, 1});
  const Tensor y = Labels({0, 1, 1, 0});
  for (SplitCriterion criterion : {SplitCriterion::kGini, SplitCriterion::kEntropy}) {
    DecisionTreeClassifier::Options options;
    options.criterion = criterion;
    DecisionTreeClassifier tree(options);
    ASSERT_TRUE(tree.Fit(x, y).ok());
    EXPECT_EQ(tree.depth(), 2);
    EXPECT_EQ(tree.num_leaves(), 4);
    EXPECT_EQ(ToVector(tree.Predict(x)), ToVector(y));
  }
}

TEST(DecisionTreeClassifierTest, DepthZeroIsTheClassPrior) {
  const Tensor x = Tensor::FromValues(Shape{4, 1}, {0, 1, 2, 3});
  DecisionTreeClassifier::Options options;
  options.limits.max_depth = 0;
  DecisionTreeClassifier tree(options);
  ASSERT_TRUE(tree.Fit(x, Labels({0, 2, 2, 2})).ok());
  const Tensor p = tree.PredictProba(Tensor::FromValues(Shape{1, 1}, {0}));
  ASSERT_EQ(p.dim(1), 3);
  EXPECT_FLOAT_EQ(p.data<float>()[0], 0.25f);
  EXPECT_FLOAT_EQ(p.data<float>()[1], 0);
  EXPECT_FLOAT_EQ(p.data<float>()[2], 0.75f);
}

TEST(DecisionTreeClassifierTest, ImportanceGoesToTheInformativeFeature) {
  // Feature 0 decides the label; feature 1 is noise.
  random::Generator gen(3);
  const Tensor x = random::Normal(Shape{200, 2}, gen);
  std::vector<std::int32_t> labels;
  for (std::int64_t i = 0; i < 200; ++i) labels.push_back(x.At<float>({i, 0}) > 0.3f ? 1 : 0);
  DecisionTreeClassifier tree;
  ASSERT_TRUE(tree.Fit(x, Labels(labels)).ok());
  const Tensor importances = tree.feature_importances();
  EXPECT_FLOAT_EQ(importances.data<float>()[0], 1);
  EXPECT_FLOAT_EQ(importances.data<float>()[1], 0);
  EXPECT_EQ(tree.num_leaves(), 2);
}

TEST(DecisionTreeClassifierTest, RespectsLeafAndSplitLimits) {
  random::Generator gen(5);
  const Tensor x = random::Normal(Shape{300, 3}, gen);
  std::vector<std::int32_t> labels;
  for (std::int64_t i = 0; i < 300; ++i)
    labels.push_back(static_cast<std::int32_t>(gen.UniformInt(3)));
  DecisionTreeClassifier::Options options;
  options.limits.min_samples_leaf = 7;
  options.limits.max_depth = 6;
  DecisionTreeClassifier tree(options);
  ASSERT_TRUE(tree.Fit(x, Labels(labels)).ok());
  EXPECT_LE(tree.depth(), 6);
  for (const internal::TreeNode& node : tree.tree().nodes) EXPECT_GE(node.num_samples, 7);
}

TEST(DecisionTreeClassifierTest, FeatureSubsamplingIsSeeded) {
  random::Generator gen(9);
  const Tensor x = random::Normal(Shape{150, 6}, gen);
  std::vector<std::int32_t> labels;
  for (std::int64_t i = 0; i < 150; ++i) {
    labels.push_back(x.At<float>({i, 0}) + x.At<float>({i, 4}) > 0 ? 1 : 0);
  }
  DecisionTreeClassifier::Options options;
  options.limits.feature_subset = FeatureSubset::kSqrt;
  options.seed = 4;
  DecisionTreeClassifier a(options);
  DecisionTreeClassifier b(options);
  ASSERT_TRUE(a.Fit(x, Labels(labels)).ok());
  ASSERT_TRUE(b.Fit(x, Labels(labels)).ok());
  EXPECT_EQ(ToVector(a.Predict(x)), ToVector(b.Predict(x)));
  EXPECT_EQ(ToVector(a.Predict(x)), labels);
}

TEST(FeaturesPerSplitTest, ResolvesSubsets) {
  TreeLimits limits;
  EXPECT_EQ(internal::FeaturesPerSplit(limits, 10), 10);
  limits.feature_subset = FeatureSubset::kSqrt;
  EXPECT_EQ(internal::FeaturesPerSplit(limits, 10), 3);
  limits.feature_subset = FeatureSubset::kLog2;
  EXPECT_EQ(internal::FeaturesPerSplit(limits, 10), 3);
  EXPECT_EQ(internal::FeaturesPerSplit(limits, 1), 1);
  limits.max_features = 20;
  EXPECT_EQ(internal::FeaturesPerSplit(limits, 10), 10);
}

TEST(DecisionTreeRegressorTest, StumpPredictsMeansOfEachSide) {
  const Tensor x = Tensor::FromValues(Shape{4, 1}, {0, 1, 2, 3});
  const Tensor y = Tensor::FromValues(Shape{4}, {0, 0, 10, 12});
  DecisionTreeRegressor::Options options;
  options.limits.max_depth = 1;
  DecisionTreeRegressor tree(options);
  ASSERT_TRUE(tree.Fit(x, y).ok());
  EXPECT_DOUBLE_EQ(tree.tree().nodes[0].threshold, 1.5);
  const Tensor pred = tree.Predict(Tensor::FromValues(Shape{2, 1}, {0.5f, 2.5f}));
  EXPECT_FLOAT_EQ(pred.data<float>()[0], 0);
  EXPECT_FLOAT_EQ(pred.data<float>()[1], 11);
}

TEST(DecisionTreeRegressorTest, FullyGrownTreeMemorizesDistinctPoints) {
  random::Generator gen(11);
  const Tensor x = random::Normal(Shape{100, 2}, gen);
  const Tensor y = random::Normal(Shape{100}, gen);
  DecisionTreeRegressor tree;
  ASSERT_TRUE(tree.Fit(x, y).ok());
  EXPECT_EQ(tree.num_leaves(), 100);
  const Tensor pred = tree.Predict(x);
  for (std::int64_t i = 0; i < 100; ++i) EXPECT_FLOAT_EQ(pred.data<float>()[i], y.data<float>()[i]);
}

TEST(DecisionTreeRegressorTest, ConstantTargetIsOneLeaf) {
  const Tensor x = Tensor::FromValues(Shape{3, 1}, {0, 1, 2});
  DecisionTreeRegressor tree;
  ASSERT_TRUE(tree.Fit(x, Tensor::FromValues(Shape{3}, {0.1f, 0.1f, 0.1f})).ok());
  EXPECT_EQ(tree.num_leaves(), 1);
}

}  // namespace
}  // namespace rml::classical

#include "rml/classical/gradient_boosting.h"

#include <cmath>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::classical {
namespace {

Tensor Labels(const std::vector<std::int32_t>& v) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(v.size())}, v);
}

double Accuracy(const Tensor& pred, const std::vector<std::int32_t>& y) {
  std::int64_t correct = 0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    correct += pred.data<std::int32_t>()[i] == y[i] ? 1 : 0;
  }
  return static_cast<double>(correct) / static_cast<double>(y.size());
}

TEST(BinMapperTest, FewDistinctValuesSplitAtMidpoints) {
  const linalg::Matrix x =
      linalg::Matrix::FromTensor(Tensor::FromValues(Shape{5, 1}, {3, 1, 3, 2, 1}));
  const internal::BinMapper mapper = internal::FitBinMapper(x, 255);
  EXPECT_EQ(mapper.thresholds[0], (std::vector<double>{1.5, 2.5}));
  EXPECT_EQ(mapper.NumBins(0), 3);
  EXPECT_EQ(mapper.Bin(0, 1), 0);
  EXPECT_EQ(mapper.Bin(0, 1.5), 0);
  EXPECT_EQ(mapper.Bin(0, 2), 1);
  EXPECT_EQ(mapper.Bin(0, 100), 2);
}

TEST(BinMapperTest, ManyValuesUseQuantiles) {
  random::Generator gen(1);
  const linalg::Matrix x = linalg::Matrix::FromTensor(random::Normal(Shape{5000, 1}, gen));
  const internal::BinMapper mapper = internal::FitBinMapper(x, 16);
  ASSERT_EQ(mapper.NumBins(0), 16);
  std::vector<int> counts(16);
  for (std::int64_t i = 0; i < x.rows(); ++i) ++counts[mapper.Bin(0, x(i, 0))];
  for (int c : counts) EXPECT_NEAR(c, 5000 / 16, 15);
}

TEST(GradientBoostingRegressorTest, OneRoundTakesTheNewtonStep) {
  // Baseline 5, gradients (5, 5, -5, -5): with l2 = 2 the leaves step by
  // -G / (H + l2) = -/+ 10 / 4.
  const Tensor x = Tensor::FromValues(Shape{4, 1}, {0, 1, 2, 3});
  const Tensor y = Tensor::FromValues(Shape{4}, {0, 0, 10, 10});
  GradientBoostingRegressor::Options options;
  options.max_iterations = 1;
  options.learning_rate = 1;
  options.min_samples_leaf = 1;
  options.l2 = 2;
  GradientBoostingRegressor model(options);
  ASSERT_TRUE(model.Fit(x, y).ok());
  const internal::BoostedTree& tree = model.booster().trees()[0][0];
  EXPECT_EQ(tree.num_leaves(), 2);
  EXPECT_DOUBLE_EQ(tree.nodes[0].threshold, 1.5);
  const Tensor pred = model.Predict(x);
  EXPECT_FLOAT_EQ(pred.data<float>()[0], 2.5f);
  EXPECT_FLOAT_EQ(pred.data<float>()[3], 7.5f);
}

TEST(GradientBoostingRegressorTest, ZeroRoundsPredictTheMean) {
  GradientBoostingRegressor::Options options;
  options.max_iterations = 0;
  GradientBoostingRegressor model(options);
  ASSERT_TRUE(
      model.Fit(Tensor::FromValues(Shape{3, 1}, {0, 1, 2}), Tensor::FromValues(Shape{3}, {1, 2, 6}))
          .ok());
  EXPECT_FLOAT_EQ(model.Predict(Tensor::FromValues(Shape{1, 1}, {9})).data<float>()[0], 3);
}

TEST(GradientBoostingRegressorTest, FitsANoisySine) {
  random::Generator gen(2);
  const std::int64_t n = 1000;
  const Tensor x = random::Uniform(Shape{n, 2}, gen, -3, 3);
  std::vector<float> y;
  for (std::int64_t i = 0; i < n; ++i) {
    y.push_back(std::sin(x.At<float>({i, 0})) + 0.1f * gen.NextNormal());
  }
  GradientBoostingRegressor model;
  ASSERT_TRUE(model.Fit(x, Tensor::FromValues<float>(Shape{n}, y)).ok());
  const std::vector<double>& loss = model.train_loss();
  ASSERT_EQ(loss.size(), 100u);
  for (std::size_t t = 1; t < loss.size(); ++t) EXPECT_LE(loss[t], loss[t - 1] + 1e-12);

  const Tensor test = random::Uniform(Shape{500, 2}, gen, -2.5f, 2.5f);
  const Tensor pred = model.Predict(test);
  double mse = 0;
  for (std::int64_t i = 0; i < 500; ++i) {
    const double err = pred.data<float>()[i] - std::sin(test.At<float>({i, 0}));
    mse += err * err / 500;
  }
  EXPECT_LT(mse, 0.01);
}

TEST(GradientBoostingClassifierTest, BinaryCurvedBoundary) {
  random::Generator gen(3);
  auto make = [&](std::int64_t n, std::vector<std::int32_t>& labels) {
    Tensor x = random::Normal(Shape{n, 3}, gen);
    for (std::int64_t i = 0; i < n; ++i) {
      const float a = x.At<float>({i, 0});
      labels.push_back(a * a + x.At<float>({i, 1}) > 1 ? 1 : 0);
    }
    return x;
  };
  std::vector<std::int32_t> train_y;
  std::vector<std::int32_t> test_y;
  const Tensor train_x = make(1000, train_y);
  const Tensor test_x = make(1000, test_y);
  GradientBoostingClassifier model;
  ASSERT_TRUE(model.Fit(train_x, Labels(train_y)).ok());
  EXPECT_EQ(model.num_classes(), 2);
  EXPECT_LT(model.train_loss().back(), 0.5 * model.train_loss().front());
  EXPECT_GT(Accuracy(model.Predict(test_x), test_y), 0.93);
  const Tensor proba = model.PredictProba(test_x);
  EXPECT_NEAR(proba.At<float>({0, 0}) + proba.At<float>({0, 1}), 1, 1e-6);
}

TEST(GradientBoostingClassifierTest, MulticlassBlobs) {
  random::Generator gen(4);
  const float centers[3][2] = {{0, 0}, {3, 0}, {0, 3}};
  std::vector<float> values;
  std::vector<std::int32_t> labels;
  for (int i = 0; i < 600; ++i) {
    const int c = i % 3;
    values.push_back(centers[c][0] + 0.7f * gen.NextNormal());
    values.push_back(centers[c][1] + 0.7f * gen.NextNormal());
    labels.push_back(c);
  }
  const Tensor x = Tensor::FromValues<float>(Shape{600, 2}, values);
  GradientBoostingClassifier::Options options;
  options.max_iterations = 50;
  GradientBoostingClassifier model(options);
  ASSERT_TRUE(model.Fit(x, Labels(labels)).ok());
  EXPECT_EQ(model.booster().trees()[0].size(), 3u);
  EXPECT_GT(Accuracy(model.Predict(x), labels), 0.95);
  const Tensor proba = model.PredictProba(x);
  EXPECT_NEAR(proba.At<float>({5, 0}) + proba.At<float>({5, 1}) + proba.At<float>({5, 2}), 1, 1e-5);
}

TEST(GradientBoostingClassifierTest, ZeroRoundsPredictThePrior) {
  GradientBoostingClassifier::Options options;
  options.max_iterations = 0;
  GradientBoostingClassifier model(options);
  ASSERT_TRUE(model.Fit(Tensor::FromValues(Shape{4, 1}, {0, 1, 2, 3}), Labels({0, 1, 1, 1})).ok());
  const Tensor proba = model.PredictProba(Tensor::FromValues(Shape{1, 1}, {0}));
  EXPECT_NEAR(proba.data<float>()[1], 0.75, 1e-6);
}

TEST(GradientBoostingClassifierTest, OneClassIsAnError) {
  GradientBoostingClassifier model;
  EXPECT_EQ(model.Fit(Tensor::FromValues(Shape{2, 1}, {0, 1}), Labels({0, 0})).code(),
            StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::classical

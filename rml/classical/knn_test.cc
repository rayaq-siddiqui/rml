#include "rml/classical/knn.h"

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::classical {
namespace {

Tensor Labels(const std::vector<std::int32_t>& v) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(v.size())}, v);
}

// Points on a line at 0, 1, 2, 10, 11 with classes 0, 0, 1, 1, 1.
const Tensor& LineX() {
  static const Tensor* x = new Tensor(Tensor::FromValues(Shape{5, 1}, {0, 1, 2, 10, 11}));
  return *x;
}

TEST(KNeighborsClassifierTest, VotesAmongNearest) {
  NeighborsOptions options;
  options.k = 3;
  KNeighborsClassifier model(options);
  ASSERT_TRUE(model.Fit(LineX(), Labels({0, 0, 1, 1, 1})).ok());
  const Tensor q = Tensor::FromValues(Shape{3, 1}, {0.4f, 1.9f, 9});
  // Neighbors: {0,1,2} -> 2/3 class 0; {2,1,0} -> 2/3 class 0; {10,11,2} -> class 1.
  const Tensor probs = model.PredictProba(q);
  EXPECT_NEAR(probs.At<float>({0, 0}), 2.0 / 3, 1e-6);
  EXPECT_NEAR(probs.At<float>({2, 1}), 1, 1e-6);
  const Tensor pred = model.Predict(q);
  EXPECT_EQ(pred.At<std::int32_t>({0}), 0);
  EXPECT_EQ(pred.At<std::int32_t>({1}), 0);
  EXPECT_EQ(pred.At<std::int32_t>({2}), 1);
}

TEST(KNeighborsClassifierTest, DistanceWeightsFavorCloserPoints) {
  NeighborsOptions options;
  options.k = 3;
  options.weights = NeighborWeights::kDistance;
  KNeighborsClassifier model(options);
  ASSERT_TRUE(model.Fit(LineX(), Labels({0, 0, 1, 1, 1})).ok());
  // At 1.9: distances 0.1 (class 1), 0.9 and 1.9 (class 0).
  const Tensor probs = model.PredictProba(Tensor::FromValues(Shape{1, 1}, {1.9f}));
  const double w1 = 1 / 0.1;
  const double w0 = 1 / 0.9 + 1 / 1.9;
  EXPECT_NEAR(probs.At<float>({0, 1}), w1 / (w0 + w1), 1e-5);
  // An exact match takes all the weight.
  const Tensor exact = model.PredictProba(Tensor::FromValues(Shape{1, 1}, {2}));
  EXPECT_EQ(exact.At<float>({0, 1}), 1);
}

TEST(KNeighborsClassifierTest, TiesBreakDeterministically) {
  NeighborsOptions options;
  options.k = 2;
  KNeighborsClassifier model(options);
  // Query 1 is equidistant from both points; the vote ties and goes to class 0.
  ASSERT_TRUE(model.Fit(Tensor::FromValues(Shape{2, 1}, {0, 2}), Labels({1, 0})).ok());
  EXPECT_EQ(model.Predict(Tensor::FromValues(Shape{1, 1}, {1})).At<std::int32_t>({0}), 0);
}

TEST(KNeighborsClassifierTest, KLargerThanDataIsAnError) {
  NeighborsOptions options;
  options.k = 6;
  KNeighborsClassifier model(options);
  EXPECT_EQ(model.Fit(LineX(), Labels({0, 0, 1, 1, 1})).code(), StatusCode::kInvalidArgument);
}

TEST(KNeighborsRegressorTest, AveragesNeighborTargets) {
  const Tensor y = Tensor::FromValues(Shape{5}, {0, 2, 4, 20, 22});
  NeighborsOptions options;
  options.k = 2;
  KNeighborsRegressor uniform(options);
  ASSERT_TRUE(uniform.Fit(LineX(), y).ok());
  const Tensor q = Tensor::FromValues(Shape{2, 1}, {0.25f, 10.5f});
  const Tensor pred = uniform.Predict(q);
  EXPECT_NEAR(pred.At<float>({0}), 1, 1e-6);
  EXPECT_NEAR(pred.At<float>({1}), 21, 1e-6);

  options.weights = NeighborWeights::kDistance;
  KNeighborsRegressor weighted(options);
  ASSERT_TRUE(weighted.Fit(LineX(), y).ok());
  // At 0.25: weights 4 (target 0) and 4/3 (target 2) -> 2 * (4/3) / (16/3) = 0.5.
  EXPECT_NEAR(weighted.Predict(q).At<float>({0}), 0.5, 1e-6);
}

}  // namespace
}  // namespace rml::classical

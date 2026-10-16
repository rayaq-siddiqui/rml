#include "rml/metrics/classification.h"

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::metrics {
namespace {

Tensor Labels(const std::vector<std::int32_t>& v) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(v.size())}, v);
}

// sklearn reference values for this example are in the comments.
const Tensor kTrue = Labels({0, 0, 0, 1, 1, 1, 1, 2, 2, 2});
const Tensor kPred = Labels({0, 1, 0, 1, 1, 2, 1, 2, 0, 2});

TEST(ConfusionMatrixTest, RowsAreTrueClasses) {
  const Tensor c = ConfusionMatrix(kTrue, kPred, 3);
  EXPECT_EQ(c.dtype(), DType::kI32);
  const std::vector<std::int32_t> expected = {2, 1, 0, 0, 3, 1, 1, 0, 2};
  for (int i = 0; i < 9; ++i) EXPECT_EQ(c.data<std::int32_t>()[i], expected[i]) << i;
}

TEST(ConfusionMatrixTest, RejectsOutOfRangeLabels) {
  EXPECT_DEATH(ConfusionMatrix(Labels({0, 3}), Labels({0, 1}), 3), "out of range");
}

TEST(AccuracyTest, CountsMatches) {
  EXPECT_FLOAT_EQ(Accuracy(kTrue, kPred), 0.7f);
  // recalls 2/3, 3/4, 2/3
  EXPECT_NEAR(BalancedAccuracy(kTrue, kPred, 3), (2.0 / 3 + 0.75 + 2.0 / 3) / 3, 1e-6);
}

TEST(PrecisionRecallF1Test, PerClass) {
  const std::vector<ClassScores> s = PerClassScores(ConfusionMatrix(kTrue, kPred, 3));
  ASSERT_EQ(s.size(), 3u);
  EXPECT_NEAR(s[0].precision, 2.0 / 3, 1e-6);
  EXPECT_NEAR(s[0].recall, 2.0 / 3, 1e-6);
  EXPECT_NEAR(s[1].precision, 0.75, 1e-6);
  EXPECT_NEAR(s[1].recall, 0.75, 1e-6);
  EXPECT_NEAR(s[2].precision, 2.0 / 3, 1e-6);
  EXPECT_NEAR(s[2].recall, 2.0 / 3, 1e-6);
  EXPECT_EQ(s[1].support, 4);
}

TEST(PrecisionRecallF1Test, Averages) {
  // sklearn: precision_recall_fscore_support(average="macro") = 0.6944, 0.6944, 0.6944
  const ClassScores macro = PrecisionRecallF1(kTrue, kPred, 3, Average::kMacro);
  EXPECT_NEAR(macro.precision, 0.694444, 1e-5);
  EXPECT_NEAR(macro.f1, 0.694444, 1e-5);
  EXPECT_EQ(macro.support, 10);
  // weighted = (3 * 2/3 + 4 * 3/4 + 3 * 2/3) / 10 = 0.7
  const ClassScores weighted = PrecisionRecallF1(kTrue, kPred, 3, Average::kWeighted);
  EXPECT_NEAR(weighted.recall, 0.7, 1e-6);
  const ClassScores micro = PrecisionRecallF1(kTrue, kPred, 3, Average::kMicro);
  EXPECT_FLOAT_EQ(micro.f1, 0.7f);
}

TEST(PrecisionRecallF1Test, BinaryAndZeroDivision) {
  const Tensor truth = Labels({1, 1, 0, 0, 1});
  const Tensor pred = Labels({1, 0, 0, 1, 1});
  const ClassScores s = PrecisionRecallF1(truth, pred, 2, Average::kBinary);
  EXPECT_NEAR(s.precision, 2.0 / 3, 1e-6);
  EXPECT_NEAR(s.recall, 2.0 / 3, 1e-6);
  EXPECT_EQ(s.support, 3);
  // Never predicting the positive class: precision is 0/0, reported as 0.
  const ClassScores none = PrecisionRecallF1(truth, Labels({0, 0, 0, 0, 0}), 2, Average::kBinary);
  EXPECT_EQ(none.precision, 0.0f);
  EXPECT_EQ(none.f1, 0.0f);
}

TEST(FBetaTest, WeightsRecall) {
  EXPECT_FLOAT_EQ(FBeta(0.5f, 0.5f, 2), 0.5f);
  EXPECT_NEAR(FBeta(1.0f, 0.5f, 2), 5 * 0.5 / (4 + 0.5), 1e-6);
  EXPECT_NEAR(FBeta(1.0f, 0.5f, 0.5f), 1.25 * 0.5 / (0.25 + 0.5), 1e-6);
}

TEST(MatthewsCorrelationTest, KnownValues) {
  // (7 * 10 - 34) / (100 - 34) = 36 / 66
  EXPECT_NEAR(MatthewsCorrelation(kTrue, kPred, 3), 36.0 / 66, 1e-6);
  EXPECT_FLOAT_EQ(MatthewsCorrelation(kTrue, kTrue, 3), 1.0f);
  const Tensor truth = Labels({0, 1, 0, 1});
  EXPECT_FLOAT_EQ(MatthewsCorrelation(truth, Labels({1, 0, 1, 0}), 2), -1.0f);
  EXPECT_EQ(MatthewsCorrelation(truth, Labels({1, 1, 1, 1}), 2), 0.0f);
}

}  // namespace
}  // namespace rml::metrics

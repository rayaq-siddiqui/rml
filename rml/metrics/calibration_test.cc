#include "rml/metrics/calibration.h"

#include <cmath>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::metrics {
namespace {

Tensor Labels(const std::vector<std::int32_t>& v) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(v.size())}, v);
}

TEST(LogLossTest, BinaryAndMulticlassAgree) {
  const Tensor labels = Labels({1, 0, 1});
  const Tensor p = Tensor::FromValues(Shape{3}, {0.9f, 0.2f, 0.6f});
  const double expected = -(std::log(0.9) + std::log(0.8) + std::log(0.6)) / 3;
  EXPECT_NEAR(LogLoss(labels, p), expected, 1e-6);
  const Tensor rows = Tensor::FromValues(Shape{3, 2}, {0.1f, 0.9f, 0.8f, 0.2f, 0.4f, 0.6f});
  EXPECT_NEAR(LogLoss(labels, rows), expected, 1e-6);
}

TEST(LogLossTest, ClipsCertainMistakes) {
  const float loss = LogLoss(Labels({1}), Tensor::FromValues(Shape{1}, {0.0f}));
  EXPECT_TRUE(std::isfinite(loss));
  EXPECT_NEAR(loss, -std::log(1e-15), 1e-3);
  EXPECT_NEAR(LogLoss(Labels({1}), Tensor::FromValues(Shape{1}, {0.0f}), 1e-3), -std::log(1e-3),
              1e-5);
}

TEST(BrierScoreTest, KnownValues) {
  // scikit-learn's brier_score_loss docs example: 0.0375.
  const Tensor labels = Labels({0, 1, 1, 0});
  EXPECT_NEAR(BrierScore(labels, Tensor::FromValues(Shape{4}, {0.1f, 0.9f, 0.8f, 0.3f})), 0.0375,
              1e-6);
  const Tensor rows = Tensor::FromValues(Shape{2, 3}, {0.7f, 0.2f, 0.1f, 0.1f, 0.1f, 0.8f});
  // ((0.3^2 + 0.2^2 + 0.1^2) + (0.1^2 + 0.9^2 + 0.8^2)) / 2
  EXPECT_NEAR(BrierScore(Labels({0, 1}), rows), (0.14 + 1.46) / 2, 1e-6);
}

TEST(ReliabilityDiagramTest, BinsByTopLabelConfidence) {
  const Tensor labels = Labels({0, 1, 1, 0});
  const Tensor rows =
      Tensor::FromValues(Shape{4, 2}, {0.9f, 0.1f, 0.3f, 0.7f, 0.65f, 0.35f, 0.2f, 0.8f});
  const std::vector<ReliabilityBin> bins = ReliabilityDiagram(labels, rows, 4);
  ASSERT_EQ(bins.size(), 4u);
  EXPECT_EQ(bins[0].count + bins[1].count, 0);
  // (0.5, 0.75]: confidences 0.7 (right) and 0.65 (wrong).
  EXPECT_EQ(bins[2].count, 2);
  EXPECT_NEAR(bins[2].confidence, 0.675, 1e-6);
  EXPECT_FLOAT_EQ(bins[2].accuracy, 0.5f);
  // (0.75, 1]: 0.9 (right) and 0.8 (wrong).
  EXPECT_EQ(bins[3].count, 2);
  EXPECT_NEAR(bins[3].confidence, 0.85, 1e-6);
  EXPECT_FLOAT_EQ(bins[3].lower, 0.75f);
  EXPECT_NEAR(ExpectedCalibrationError(labels, rows, 4), 0.5 * 0.175 + 0.5 * 0.35, 1e-6);
}

TEST(ExpectedCalibrationErrorTest, CalibratedSamplesScoreNearZero) {
  // Labels drawn with exactly the stated probability are calibrated, so ECE
  // shrinks with n; a model that is always 99% sure is far off.
  random::Generator gen(11);
  const int n = 20000;
  std::vector<std::int32_t> labels;
  std::vector<float> probs;
  for (int i = 0; i < n; ++i) {
    const float p = gen.NextFloat();
    probs.push_back(p);
    labels.push_back(gen.NextFloat() < p ? 1 : 0);
  }
  const Tensor y = Labels(labels);
  EXPECT_LT(ExpectedCalibrationError(y, Tensor::FromValues<float>(Shape{n}, probs), 10), 0.02f);
  std::vector<float> overconfident;
  for (float p : probs) overconfident.push_back(p > 0.5f ? 0.99f : 0.01f);
  EXPECT_GT(ExpectedCalibrationError(y, Tensor::FromValues<float>(Shape{n}, overconfident), 10),
            0.2f);
}

}  // namespace
}  // namespace rml::metrics

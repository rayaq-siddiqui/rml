#include "rml/losses/classification.h"

#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/grad_check.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/losses/reduction.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::losses {
namespace {

float Value(const Variable& v) { return v.value().data<float>()[0]; }

Tensor Labels(const Shape& shape, std::vector<std::int32_t> values) {
  return Tensor::FromValues<std::int32_t>(shape, values);
}

TEST(BinaryCrossEntropyTest, MatchesTheDefinition) {
  const std::vector<float> x = {-3, -0.5f, 0, 2, 40};
  const std::vector<float> y = {0, 1, 0.3f, 1, 0};
  Tensor per =
      BinaryCrossEntropyWithLogits(Variable(Tensor::FromValues<float>(Shape{5}, x)),
                                   Tensor::FromValues<float>(Shape{5}, y), Reduction::kNone)
          .value();
  for (int i = 0; i < 4; ++i) {
    const double p = 1 / (1 + std::exp(-static_cast<double>(x[i])));
    EXPECT_NEAR(per.data<float>()[i], -(y[i] * std::log(p) + (1 - y[i]) * std::log(1 - p)), 1e-6);
  }
  // A confidently wrong logit costs about the logit, without overflowing.
  EXPECT_NEAR(per.data<float>()[4], 40, 1e-5);
}

TEST(BinaryCrossEntropyTest, GradientIsSigmoidMinusTargetIncludingAtZero) {
  Variable x(Tensor::FromValues(Shape{3}, {0, 1, -2}), /*requires_grad=*/true);
  BinaryCrossEntropyWithLogits(x, Tensor::FromValues(Shape{3}, {1, 0, 1}), Reduction::kSum)
      .Backward();
  EXPECT_FLOAT_EQ(x.grad().data<float>()[0], 0.5f - 1);
  EXPECT_FLOAT_EQ(x.grad().data<float>()[1], 1 / (1 + std::exp(-1.0f)));
  EXPECT_FLOAT_EQ(x.grad().data<float>()[2], 1 / (1 + std::exp(2.0f)) - 1);
}

TEST(BinaryCrossEntropyTest, Gradients) {
  random::Generator gen(1);
  const Tensor y = random::Uniform(Shape{3, 4}, gen);
  Status status = autograd::GradCheck(
      [&](std::span<const Variable> in) { return BinaryCrossEntropyWithLogits(in[0], y); },
      std::vector<Tensor>{random::Normal(Shape{3, 4}, gen)});
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(CrossEntropyTest, IsNegativeLogSoftmaxAtTheTarget) {
  Tensor logits = Tensor::FromValues(Shape{2, 3}, {1, 2, 3, 0, 0, 0});
  Tensor per = CrossEntropyWithLogits(Variable(logits), Labels(Shape{2}, {2, 1}),
                                      {.reduction = Reduction::kNone})
                   .value();
  ASSERT_EQ(per.shape(), (Shape{2}));
  EXPECT_NEAR(per.data<float>()[0], std::log(std::exp(1.0) + std::exp(2.0) + std::exp(3.0)) - 3,
              1e-6);
  EXPECT_NEAR(per.data<float>()[1], std::log(3.0), 1e-6);
}

TEST(CrossEntropyTest, IgnoredRowsAreLeftOutOfTheMean) {
  Tensor logits = Tensor::FromValues(Shape{3, 2}, {5, 0, 0, 0, -7, 9});
  const float with_ignored =
      Value(CrossEntropyWithLogits(Variable(logits), Labels(Shape{3}, {-100, 1, -100})));
  EXPECT_NEAR(with_ignored, std::log(2.0), 1e-6);
  const float all_ignored = Value(CrossEntropyWithLogits(
      Variable(logits), Labels(Shape{3}, {-1, -1, -1}), {.ignore_index = -1}));
  EXPECT_EQ(all_ignored, 0);
}

TEST(CrossEntropyTest, LabelSmoothingMixesInTheUniformTarget) {
  Tensor logits = Tensor::FromValues(Shape{1, 4}, {2, -1, 0.5f, 0});
  Tensor log_p = LogSoftmax(logits, -1);
  const float eps = 0.2f;
  double expected = 0;
  for (int c = 0; c < 4; ++c) {
    const double q = (c == 2 ? 1 - eps : 0) + eps / 4;
    expected -= q * log_p.data<float>()[c];
  }
  EXPECT_NEAR(Value(CrossEntropyWithLogits(Variable(logits), Labels(Shape{1}, {2}),
                                           {.label_smoothing = eps})),
              expected, 1e-6);
}

TEST(CrossEntropyTest, LeadingAxesAreRows) {
  random::Generator gen(2);
  Tensor logits = random::Normal(Shape{2, 3, 5}, gen);
  Tensor targets = Labels(Shape{2, 3}, {0, 4, 1, 2, 3, 0});
  const float batched = Value(CrossEntropyWithLogits(Variable(logits), targets));
  const float flat = Value(
      CrossEntropyWithLogits(Variable(logits.Reshape(Shape{6, 5})), targets.Reshape(Shape{6})));
  EXPECT_FLOAT_EQ(batched, flat);
}

TEST(CrossEntropyTest, Gradients) {
  random::Generator gen(3);
  const Tensor targets = Labels(Shape{2, 3}, {0, -100, 4, 4, 1, 1});
  for (float smoothing : {0.0f, 0.1f}) {
    for (Reduction reduction : {Reduction::kMean, Reduction::kSum, Reduction::kNone}) {
      Status status = autograd::GradCheck(
          [&](std::span<const Variable> in) {
            return CrossEntropyWithLogits(in[0], targets,
                                          {.label_smoothing = smoothing, .reduction = reduction});
          },
          std::vector<Tensor>{random::Normal(Shape{2, 3, 5}, gen)});
      EXPECT_TRUE(status.ok()) << status.message();
    }
  }
}

TEST(HingeLossTest, IsZeroBeyondTheMargin) {
  Tensor per = HingeLoss(Variable(Tensor::FromValues(Shape{4}, {2, 0.5f, -1, 0.25f})),
                         Tensor::FromValues(Shape{4}, {1, 1, 1, -1}), Reduction::kNone)
                   .value();
  const std::vector<float> expected = {0, 0.5f, 2, 1.25f};
  for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(per.data<float>()[i], expected[i]) << i;
}

TEST(KlDivLossTest, MatchesTheDistributionsModule) {
  Tensor p = Tensor::FromValues(Shape{2, 3}, {0.2f, 0.3f, 0.5f, 0, 0.5f, 0.5f});
  Tensor q = Tensor::FromValues(Shape{2, 3}, {0.1f, 0.6f, 0.3f, 0.2f, 0.2f, 0.6f});
  Tensor per = KlDivLoss(Variable(Log(q)), p, Reduction::kNone).value();
  Tensor expected = random::KlDivergence(random::Categorical(p), random::Categorical(q));
  EXPECT_TRUE(AllClose(per, expected, 1e-5f, 1e-6f));
  EXPECT_NEAR(Value(KlDivLoss(Variable(Log(p.Slice(0, 0, 1))), p.Slice(0, 0, 1))), 0, 1e-7);
}

TEST(KlDivLossTest, Gradients) {
  random::Generator gen(4);
  const Tensor p = Softmax(random::Normal(Shape{3, 4}, gen), -1);
  Status status = autograd::GradCheck(
      [&](std::span<const Variable> in) { return KlDivLoss(autograd::LogSoftmax(in[0], -1), p); },
      std::vector<Tensor>{random::Normal(Shape{3, 4}, gen)});
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(ClassificationLossDeathTest, BadTargets) {
  Variable logits(Tensor::Zeros(Shape{2, 3}));
  EXPECT_DEATH(CrossEntropyWithLogits(logits, Labels(Shape{2}, {0, 3})), "out of range");
  EXPECT_DEATH(CrossEntropyWithLogits(logits, Tensor::Zeros(Shape{2})), "i32 targets");
  EXPECT_DEATH(CrossEntropyWithLogits(logits, Labels(Shape{3}, {0, 0, 0})), "differ in shape");
}

}  // namespace
}  // namespace rml::losses

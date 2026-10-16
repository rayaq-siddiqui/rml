#include "examples/dpo/dpo.h"

#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#include "examples/char_gpt/char_gpt.h"
#include "gtest/gtest.h"
#include "rml/autograd/grad_check.h"
#include "rml/autograd/variable.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

constexpr std::int64_t kWidth = 1 + kDigitsPerSequence;

CharGpt SmallModel(random::Generator& gen) {
  return CharGpt({.vocab_size = kNumDigits + 1,
                  .block_size = kDigitsPerSequence,
                  .embed_dim = 16,
                  .num_heads = 2,
                  .num_layers = 1},
                 gen);
}

TEST(DigitStringsTest, StartWithBosAndOftenCountUp) {
  const Tensor data = MakeDigitStrings(500, 2);
  ASSERT_EQ(data.shape(), (Shape{500, kWidth}));
  std::int64_t count_up = 0;
  for (std::int64_t i = 0; i < 500; ++i) {
    EXPECT_EQ(data.At<std::int32_t>({i, 0}), kBos);
    for (std::int64_t t = 1; t < kWidth; ++t) {
      const std::int32_t digit = data.At<std::int32_t>({i, t});
      EXPECT_GE(digit, 0);
      EXPECT_LT(digit, kNumDigits);
      if (t > 1) count_up += digit == (data.At<std::int32_t>({i, t - 1}) + 1) % kNumDigits;
    }
  }
  // Each step counts up with probability 1/2 + 1/2 * 1/10.
  const double rate = static_cast<double>(count_up) / (500.0 * (kDigitsPerSequence - 1));
  EXPECT_NEAR(rate, 0.55, 0.03);
  EXPECT_EQ(DigitSum(data, 0), [&] {
    std::int64_t sum = 0;
    for (std::int64_t t = 1; t < kWidth; ++t) sum += data.At<std::int32_t>({0, t});
    return sum;
  }());
}

// The sequence log-probability is the sum of the per-step next-token
// log-probabilities, each computed from its own prefix.
TEST(SequenceLogProbsTest, SumsNextTokenLogProbs) {
  random::Generator gen(1, /*stream=*/0);
  CharGpt model = SmallModel(gen);
  const Tensor sequences = MakeDigitStrings(3, 5);
  const Tensor log_probs = SequenceLogProbs(model, sequences).value();
  ASSERT_EQ(log_probs.shape(), (Shape{3}));
  for (std::int64_t i = 0; i < 3; ++i) {
    double expected = 0;
    for (std::int64_t t = 1; t < kWidth; ++t) {
      Tensor prefix = Tensor::Empty(Shape{1, t}, DType::kI32);
      for (std::int64_t s = 0; s < t; ++s) {
        prefix.data<std::int32_t>()[s] = sequences.At<std::int32_t>({i, s});
      }
      const Tensor logits = model.Forward(prefix).value();
      double total = 0;
      for (std::int64_t v = 0; v <= kNumDigits; ++v) {
        total += std::exp(static_cast<double>(logits.At<float>({0, t - 1, v})));
      }
      expected +=
          logits.At<float>({0, t - 1, sequences.At<std::int32_t>({i, t})}) - std::log(total);
    }
    EXPECT_NEAR(log_probs.At<float>({i}), expected, 1e-4);
  }
}

TEST(DpoLossTest, IsLog2AtZeroMarginAndHasTheRightGradient) {
  const Tensor zeros = Tensor::Zeros(Shape{4});
  const Variable loss = DpoLoss(Variable(zeros), Variable(zeros), zeros, zeros, 0.5f);
  EXPECT_NEAR(loss.value().data<float>()[0], std::log(2.0f), 1e-6);

  const Tensor reference_chosen =
      Tensor::FromValues<float>(Shape{4}, std::vector<float>{-3, -5, -2, -7});
  const Tensor reference_rejected =
      Tensor::FromValues<float>(Shape{4}, std::vector<float>{-4, -1, -6, -3});
  const std::vector<Tensor> inputs = {
      Tensor::FromValues<float>(Shape{4}, std::vector<float>{-2, -6, -1, -5}),
      Tensor::FromValues<float>(Shape{4}, std::vector<float>{-5, -2, -4, -4})};
  const auto fn = [&](std::span<const Variable> x) {
    return DpoLoss(x[0], x[1], reference_chosen, reference_rejected, 0.7f);
  };
  EXPECT_TRUE(autograd::GradCheck(fn, inputs).ok());
}

TEST(PreferencePairsTest, ChosenHasTheLargerDigitSum) {
  random::Generator init(2, /*stream=*/0);
  CharGpt model = SmallModel(init);
  random::Generator gen(3, /*stream=*/0);
  const PreferencePairs pairs = MakePreferencePairs(model, 50, gen);
  ASSERT_EQ(pairs.chosen.shape(), (Shape{50, kWidth}));
  ASSERT_EQ(pairs.rejected.shape(), (Shape{50, kWidth}));
  for (std::int64_t i = 0; i < 50; ++i) {
    EXPECT_EQ(pairs.chosen.At<std::int32_t>({i, 0}), kBos);
    EXPECT_GT(DigitSum(pairs.chosen, i), DigitSum(pairs.rejected, i));
  }
}

TEST(RunDpoTest, RaisesTheDigitSumAndOrdersHeldOutPairs) {
  const DpoResult result = RunDpo({.pretrain_size = 3000,
                                   .pretrain_epochs = 2,
                                   .num_pairs = 1000,
                                   .dpo_epochs = 4,
                                   .betas = {1.0f},
                                   .eval_samples = 1000});
  ASSERT_EQ(result.policies.size(), 1u);
  // Seed 0: the digit sum rises from 36.1 to 56.4 at a KL of 3.1 nats,
  // and 95% of held-out pairs are ordered correctly.
  EXPECT_NEAR(result.reference_digit_sum, 36, 2);
  EXPECT_GT(result.policies[0].mean_digit_sum, result.reference_digit_sum + 10);
  EXPECT_GT(result.policies[0].kl_from_reference, 0);
  EXPECT_GT(result.policies[0].pair_accuracy, 0.8f);
}

}  // namespace
}  // namespace rml::examples

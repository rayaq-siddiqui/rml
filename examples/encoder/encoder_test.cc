#include "examples/encoder/encoder.h"

#include <cmath>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

TEST(MaskedPalindromesTest, HidesOneSymbolOfAPalindrome) {
  constexpr std::int64_t kLength = 10;
  const MaskedPalindromes data = MakeMaskedPalindromes(200, kLength, 3);
  ASSERT_EQ(data.tokens.shape(), (Shape{200, kLength}));
  ASSERT_EQ(data.targets.shape(), (Shape{200, kLength}));
  std::int64_t first_half = 0;
  for (std::int64_t i = 0; i < 200; ++i) {
    const std::int64_t masked = data.masked_position.At<std::int32_t>({i});
    first_half += masked < kLength / 2;
    for (std::int64_t t = 0; t < kLength; ++t) {
      const std::int32_t token = data.tokens.At<std::int32_t>({i, t});
      const std::int32_t target = data.targets.At<std::int32_t>({i, t});
      if (t == masked) {
        EXPECT_EQ(token, kMaskToken);
        EXPECT_EQ(target, data.tokens.At<std::int32_t>({i, kLength - 1 - t}));
      } else {
        EXPECT_EQ(target, kIgnoreTarget);
        EXPECT_GE(token, 0);
        EXPECT_LT(token, kNumSymbols);
        const std::int64_t mirror = kLength - 1 - t;
        if (mirror != masked) {
          EXPECT_EQ(token, data.tokens.At<std::int32_t>({i, mirror}));
        }
      }
    }
  }
  EXPECT_GT(first_half, 70);
  EXPECT_LT(first_half, 130);
}

// Changing the last token moves the encoder's output at position 0 but not
// the causal model's, which cannot see ahead.
float FirstPositionChange(bool causal) {
  random::Generator gen(5, /*stream=*/0);
  TextEncoder model(
      {.length = 6, .embed_dim = 16, .num_heads = 2, .num_layers = 1, .causal = causal}, gen);
  const Tensor a =
      Tensor::FromValues<std::int32_t>(Shape{1, 6}, std::vector<std::int32_t>{1, 2, 3, 3, 2, 1});
  const Tensor b =
      Tensor::FromValues<std::int32_t>(Shape{1, 6}, std::vector<std::int32_t>{1, 2, 3, 3, 2, 7});
  const Tensor logits_a = model.Forward(a).value();
  const Tensor logits_b = model.Forward(b).value();
  float change = 0;
  for (std::int64_t c = 0; c < kNumSymbols; ++c) {
    change += std::abs(logits_a.At<float>({0, 0, c}) - logits_b.At<float>({0, 0, c}));
  }
  return change;
}

TEST(TextEncoderTest, OnlyTheEncoderSeesLaterTokens) {
  EXPECT_GT(FirstPositionChange(/*causal=*/false), 1e-4f);
  EXPECT_LT(FirstPositionChange(/*causal=*/true), 1e-6f);
}

TEST(CompareEncoderAndCausalTest, OnlyTheEncoderRecoversTheFirstHalf) {
  const EncoderResult result =
      CompareEncoderAndCausal({.train_size = 3000, .test_size = 500, .epochs = 3});
  ASSERT_EQ(result.encoder_loss.size(), 3u);
  // Seed 0 with the defaults in main: 100% for the encoder on both halves;
  // the causal model gets 100% on the second half and 11% on the first,
  // where chance is 12.5%.
  EXPECT_GT(result.encoder.first_half, 0.9f);
  EXPECT_GT(result.encoder.second_half, 0.9f);
  EXPECT_GT(result.causal.second_half, 0.9f);
  EXPECT_LT(result.causal.first_half, 0.3f);
  EXPECT_LT(result.encoder_loss.back(), result.causal_loss.back());
}

}  // namespace
}  // namespace rml::examples

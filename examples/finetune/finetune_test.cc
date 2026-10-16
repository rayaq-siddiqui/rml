#include "examples/finetune/finetune.h"

#include <cstdint>

#include "examples/encoder/encoder.h"
#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::examples {
namespace {

TEST(PalindromeLabelsTest, NonPalindromesDifferInOnePair) {
  constexpr std::int64_t kLength = 8;
  constexpr std::int64_t kCount = 400;
  const PalindromeLabels data = MakePalindromeLabels(kCount, kLength, 4);
  ASSERT_EQ(data.tokens.shape(), (Shape{kCount, kLength}));
  ASSERT_EQ(data.labels.shape(), (Shape{kCount}));
  std::int64_t palindromes = 0;
  for (std::int64_t i = 0; i < kCount; ++i) {
    std::int64_t mismatched_pairs = 0;
    for (std::int64_t t = 0; t < kLength / 2; ++t) {
      const std::int32_t token = data.tokens.At<std::int32_t>({i, t});
      EXPECT_GE(token, 0);
      EXPECT_LT(token, kNumSymbols);
      mismatched_pairs += token != data.tokens.At<std::int32_t>({i, kLength - 1 - t});
    }
    const std::int32_t label = data.labels.At<std::int32_t>({i});
    EXPECT_EQ(mismatched_pairs, label == 1 ? 0 : 1);
    palindromes += label;
  }
  EXPECT_GT(palindromes, 160);
  EXPECT_LT(palindromes, 240);
}

TEST(CompareFinetuningTest, FinetuningBeatsTheProbeAndScratch) {
  const FinetuneResult result = CompareFinetuning({
      .pretrain = {.train_size = 3000, .test_size = 500, .epochs = 3},
      .labelled_size = 1024,
      .test_size = 500,
      .epochs = 20,
  });
  // Seed 0: 62% from scratch, 53% for the probe and 94% fine-tuned.
  EXPECT_GT(result.finetune_accuracy, 0.85f);
  EXPECT_LT(result.probe_accuracy, 0.6f);
  EXPECT_GT(result.finetune_accuracy, result.scratch_accuracy + 0.1f);
}

}  // namespace
}  // namespace rml::examples

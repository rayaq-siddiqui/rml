#include "rml/llm/drafter.h"

#include <algorithm>
#include <cstddef>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

std::vector<TokenId> Lookup(LookupDrafter& drafter, const std::vector<TokenId>& context,
                            std::size_t max) {
  std::vector<TokenId> out;
  drafter.Draft(context, max, out);
  return out;
}

TEST(LookupDrafterTest, ProposesWhatFollowedTheLongestMatch) {
  LookupDrafter drafter;
  EXPECT_EQ(Lookup(drafter, {1, 2, 3, 4, 9, 2, 3, 7, 7, 1, 2, 3}, 2), (std::vector<TokenId>{4, 9}));
}

TEST(LookupDrafterTest, OfEqualMatchesTakesTheLatest) {
  LookupDrafter drafter;
  EXPECT_EQ(Lookup(drafter, {2, 3, 4, 5, 2, 3, 6, 5, 2, 3}, 1), (std::vector<TokenId>{6}));
}

TEST(LookupDrafterTest, ContinuesALoopPastTheEnd) {
  LookupDrafter drafter;
  EXPECT_EQ(Lookup(drafter, {8, 1, 2, 1, 2}, 5), (std::vector<TokenId>{1, 2, 1, 2, 1}));
}

TEST(LookupDrafterTest, ProposesNothingForNewText) {
  LookupDrafter drafter;
  EXPECT_TRUE(Lookup(drafter, {1, 2, 3, 4}, 4).empty());
  EXPECT_TRUE(Lookup(drafter, {1}, 4).empty());
  EXPECT_TRUE(Lookup(drafter, {}, 4).empty());
  EXPECT_TRUE(Lookup(drafter, {1, 1}, 0).empty());
}

// Rewrites `source` with one token replaced throughout, as a rename would, and
// counts forward passes.
TEST(LookupDrafterTest, LearnsAReplacement) {
  std::vector<TokenId> source;
  for (TokenId i = 0; i < 60; ++i) source.push_back(i % 12 == 7 ? 500 : 100 + i);
  std::vector<TokenId> target = source;
  std::replace(target.begin(), target.end(), 500, 600);
  std::vector<TokenId> context = source;
  context.push_back(target[0]);
  LookupDrafter drafter;
  std::size_t done = 1;
  int passes = 0;
  while (done < target.size()) {
    const std::vector<TokenId> guesses = Lookup(drafter, context, target.size() - done);
    std::size_t right = 0;
    while (right < guesses.size() && guesses[right] == target[done + right]) ++right;
    const std::size_t end = std::min(target.size(), done + right + 1);
    if (end > done + right) drafter.Observe(right, target[done + right]);
    context.insert(context.end(), target.begin() + static_cast<std::ptrdiff_t>(done),
                   target.begin() + static_cast<std::ptrdiff_t>(end));
    done = end;
    ++passes;
  }
  // The first replacement interrupts the copy once; the next four do not.
  EXPECT_LE(passes, 6);
}

TEST(LookupDrafterTest, DraftsMoreAfterSuccessAndLessAfterFailure) {
  LookupDrafter drafter;
  const std::vector<TokenId> loop = {1, 2, 3, 1, 2, 3};
  const std::size_t before = drafter.suggested_length();
  const std::vector<TokenId> guesses = Lookup(drafter, loop, before);
  drafter.Observe(guesses.size(), 1);
  EXPECT_GT(drafter.suggested_length(), before);
  Lookup(drafter, loop, 4);
  drafter.Observe(0, 9);
  EXPECT_EQ(drafter.suggested_length(), before);
}

TEST(LookupDrafterTest, ConfidenceFollowsOutcomes) {
  LookupDrafter drafter;
  const std::vector<TokenId> loop = {1, 2, 3, 1, 2, 3};
  Lookup(drafter, loop, 4);
  const double before = drafter.confidence();
  for (int i = 0; i < 5; ++i) {
    Lookup(drafter, loop, 4);
    drafter.Observe(0, 9);
  }
  Lookup(drafter, loop, 4);
  EXPECT_LT(drafter.confidence(), before);
}

TEST(ModelDrafterTest, GuessesTheModelsOwnGreedyContinuation) {
  Expected<DecoderLM> model = DecoderLM::Load("rml/llm/testdata/models/qwen2.gguf");
  ASSERT_TRUE(model.has_value());
  const auto vocab = model->config().vocab_size;
  Expected<ModelDrafter> drafter = ModelDrafter::Create(*model, vocab, 64, DType::kF32);
  ASSERT_TRUE(drafter.has_value());
  std::vector<TokenId> context = {1, 17, 33, 9, 48};
  for (int round = 0; round < 2; ++round) {
    std::vector<TokenId> out;
    ASSERT_TRUE(drafter->Draft(context, 4, 0.0, out).ok());
    ASSERT_EQ(out.size(), 4u);
    std::vector<TokenId> tokens = context;
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    for (const TokenId guess : out) {
      Expected<KvCache> cache = model->NewCache(64, DType::kF32);
      ASSERT_TRUE(cache.has_value());
      ASSERT_TRUE(model->Forward(tokens, *cache, logits).ok());
      EXPECT_EQ(guess, std::max_element(logits.begin(), logits.end()) - logits.begin());
      tokens.push_back(guess);
    }
    context.push_back(3);  // The model chose otherwise.
    ASSERT_TRUE(drafter->Draft(context, 4, 1.1, out).ok());
    EXPECT_TRUE(out.empty());  // No chance is good enough.
  }
}

TEST(ModelDrafterTest, RejectsAnotherVocabulary) {
  Expected<DecoderLM> model = DecoderLM::Load("rml/llm/testdata/models/qwen2.gguf");
  ASSERT_TRUE(model.has_value());
  EXPECT_FALSE(
      ModelDrafter::Create(*model, model->config().vocab_size + 1, 64, DType::kF32).has_value());
}

}  // namespace
}  // namespace rml::llm

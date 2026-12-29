#include "rml/llm/draft.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

using Tokens = std::vector<TokenId>;

// Plays `reply` out token by token after `prompt`, drafting as a session does.
// Returns how many passes it takes when every right guess saves one.
int PassesFor(const Tokens& prompt, const Tokens& reply, std::int64_t max_draft) {
  CopyDrafter drafter;
  Tokens context = prompt;
  Tokens draft;
  int passes = 0;
  for (std::size_t next = 0; next < reply.size(); ++passes) {
    context.push_back(reply[next++]);
    drafter.Draft(context, max_draft, draft);
    EXPECT_LE(static_cast<std::int64_t>(draft.size()), max_draft);
    for (std::size_t i = 0; i < draft.size() && next < reply.size(); ++i) {
      if (draft[i] != reply[next]) break;
      context.push_back(reply[next++]);
    }
  }
  return passes;
}

Tokens Range(TokenId begin, TokenId end) {
  Tokens out;
  for (TokenId t = begin; t < end; ++t) out.push_back(t);
  return out;
}

TEST(CopyDrafterTest, ProposesNothingWithoutARepeat) {
  CopyDrafter drafter;
  Tokens out = {1};
  drafter.Draft(Range(0, 40), 8, out);
  EXPECT_TRUE(out.empty());
  drafter.Draft(Tokens{5}, 8, out);
  EXPECT_TRUE(out.empty());
}

TEST(CopyDrafterTest, ContinuesTheRepeatedText) {
  Tokens context = Range(100, 140);
  context.insert(context.end(), {110, 111, 112});
  CopyDrafter drafter;
  Tokens out;
  drafter.Draft(context, 5, out);
  EXPECT_EQ(out, (Tokens{113, 114, 115, 116, 117}));
}

TEST(CopyDrafterTest, RunsOnIntoItsOwnDraft) {
  CopyDrafter drafter;
  Tokens out;
  drafter.Draft(Tokens{7, 8, 9, 7, 8, 9}, 7, out);
  EXPECT_EQ(out, (Tokens{7, 8, 9, 7, 8, 9, 7}));
}

TEST(CopyDrafterTest, CopiesALongTextInFewPasses) {
  const Tokens text = Range(100, 164);
  EXPECT_LE(PassesFor(text, text, 15), 3 + 64 / 16 + 1);
}

// Token 500 stands for a renamed identifier that occurs every 16 tokens. Its
// new name is one token in the first case and three in the second.
TEST(CopyDrafterTest, LearnsAReplacement) {
  for (const Tokens& name : {Tokens{900}, Tokens{900, 901, 902}}) {
    Tokens source;
    Tokens reply;
    for (TokenId line = 0; line < 8; ++line) {
      for (Tokens* text : {&source, &reply}) {
        const Tokens words = Range(100 + 20 * line, 108 + 20 * line);
        text->insert(text->end(), words.begin(), words.end());
      }
      source.push_back(500);
      reply.insert(reply.end(), name.begin(), name.end());
      for (Tokens* text : {&source, &reply}) {
        text->insert(text->end(), {40, 41, 42, 43, 44, 45, 46});
      }
    }
    // Without learning, each of the 8 lines would cost at least a pass for the
    // name and one for the rest.
    EXPECT_LE(PassesFor(source, reply, 31), 14) << name.size();
  }
}

TEST(CopyDrafterTest, FollowsACopyThatDepartsWithinOnePass) {
  Tokens context = Range(100, 140);
  CopyDrafter drafter;
  Tokens out;
  context.push_back(1);
  drafter.Draft(context, 4, out);
  EXPECT_TRUE(out.empty());
  // Copies five tokens, then has 900 for 115.
  context.insert(context.end(), {110, 111, 112, 113, 114, 900});
  drafter.Draft(context, 4, out);
  EXPECT_EQ(out, (Tokens{116, 117, 118, 119}));
}

TEST(CopyDrafterTest, SkipsDeletedText) {
  const Tokens source = Range(100, 160);
  Tokens reply = Range(100, 120);
  const Tokens rest = Range(130, 160);
  reply.insert(reply.end(), rest.begin(), rest.end());
  EXPECT_LE(PassesFor(source, reply, 31), 3 + 1 + 2);
}

TEST(CopyDrafterTest, StartsOverWhenTheContextShrinks) {
  CopyDrafter drafter;
  Tokens out;
  drafter.Draft(Tokens{1, 2, 3, 4, 1, 2, 3}, 1, out);
  EXPECT_EQ(out, (Tokens{4}));
  drafter.Draft(Tokens{5, 6, 7}, 4, out);
  EXPECT_TRUE(out.empty());
}

TEST(ModelDrafterTest, DraftsTheModelsGreedyContinuation) {
  Expected<DecoderLM> model = DecoderLM::Load("rml/llm/testdata/models/qwen2.gguf");
  ASSERT_TRUE(model.has_value()) << model.status().message();
  Expected<ModelDrafter> drafter = ModelDrafter::Create(*model, 64, DType::kF32);
  ASSERT_TRUE(drafter.has_value());
  Tokens context = {1, 17, 33, 9, 48};
  Tokens draft;
  std::vector<double> chances;
  // The second call follows on from part of the first draft.
  for (int call = 0; call < 2; ++call) {
    ASSERT_TRUE(drafter->Draft(context, {}, 6, /*token_seconds=*/1e30, draft, chances).ok());
    ASSERT_EQ(draft.size(), 6u);
    Tokens expected;
    for (std::size_t i = 0; i < draft.size(); ++i) {
      Tokens tokens = context;
      tokens.insert(tokens.end(), expected.begin(), expected.end());
      Expected<KvCache> cache = model->NewCache(64, DType::kF32);
      std::vector<float> logits(static_cast<std::size_t>(model->output_size()));
      ASSERT_TRUE(cache.has_value() && model->Forward(tokens, *cache, logits).ok());
      expected.push_back(
          static_cast<TokenId>(std::max_element(logits.begin(), logits.end()) - logits.begin()));
    }
    EXPECT_EQ(draft, expected);
    EXPECT_EQ(chances.size(), draft.size());
    EXPECT_TRUE(std::is_sorted(chances.rbegin(), chances.rend()));
    context.insert(context.end(), draft.begin(), draft.begin() + 3);
    context.push_back(2);
  }
  ASSERT_TRUE(drafter->Draft(context, {}, 6, /*token_seconds=*/0.0, draft, chances).ok());
  EXPECT_TRUE(draft.empty());
}

TEST(ModelDrafterTest, AHintChangesNothing) {
  Expected<DecoderLM> model = DecoderLM::Load("rml/llm/testdata/models/qwen2.gguf");
  ASSERT_TRUE(model.has_value()) << model.status().message();
  const Tokens context = {1, 17, 33, 9, 48};
  const auto draft = [&](const Tokens& hint, std::int64_t max) {
    Expected<ModelDrafter> drafter = ModelDrafter::Create(*model, 64, DType::kF32);
    EXPECT_TRUE(drafter.has_value());
    Tokens out;
    std::vector<double> chances;
    EXPECT_TRUE(drafter->Draft(context, hint, max, 1e30, out, chances).ok());
    // Whatever was read ahead is gone from what the next call builds on.
    Tokens longer = context;
    longer.insert(longer.end(), out.begin(), out.end());
    longer.push_back(3);
    Tokens after;
    EXPECT_TRUE(drafter->Draft(longer, {}, 4, 1e30, after, chances).ok());
    out.insert(out.end(), after.begin(), after.end());
    return out;
  };
  const Tokens plain = draft({}, 10);
  ASSERT_EQ(plain.size(), 14u);
  for (std::size_t wrong = 0; wrong <= 10; ++wrong) {
    Tokens hint(plain.begin(), plain.begin() + 10);
    if (wrong < 10) hint[wrong] = (hint[wrong] + 1) % 50;
    EXPECT_EQ(draft(hint, 10), plain) << "wrong at " << wrong;
  }
}

TEST(DraftPlannerTest, WeighsGuessesAgainstTheLongerPass) {
  DraftPlanner planner;
  planner.RecordPass(1, 0.1);
  planner.RecordPass(4, 0.2);
  // One extra token's time buys any pass of up to 16.
  EXPECT_EQ(planner.Choose(std::vector<double>{0.5, 0.3, 0.1}), 0);
  EXPECT_EQ(planner.Choose(std::vector<double>{0.6, 0.4, 0.2}), 3);
  EXPECT_EQ(planner.Choose({}), 0);
  // Passes that grow with their length are kept as short as is worth it.
  planner.RecordPass(2, 0.15);
  planner.RecordPass(8, 0.4);
  EXPECT_EQ(planner.Choose(std::vector<double>{0.9, 0.2, 0.1}), 1);
  EXPECT_EQ(planner.Choose(std::vector<double>{0.9, 0.8, 0.7, 0.6, 0.5}), 3);
}

TEST(DraftPlannerTest, ScalesTheNearestMeasuredPass) {
  DraftPlanner planner;
  planner.RecordPass(16, 0.16);
  EXPECT_NEAR(planner.PassSeconds(1), 0.1, 1e-9);
  EXPECT_NEAR(planner.PassSeconds(5), 0.16, 1e-9);
  EXPECT_GT(planner.PassSeconds(100000), planner.PassSeconds(64));
}

}  // namespace
}  // namespace rml::llm

#include "rml/llm/generation.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/prefix_store.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

constexpr char kModel[] = "rml/llm/testdata/models/qwen2.gguf";

DecoderLM LoadModel() {
  Expected<DecoderLM> model = DecoderLM::Load(kModel);
  EXPECT_TRUE(model.has_value()) << model.status().message();
  return *std::move(model);
}

Session MakeSession(DecoderLM& model, std::int64_t context_size = 64,
                    std::vector<TokenId> stop_ids = {}) {
  Expected<Session> session =
      Session::Create(model, {.temperature = 0.0f}, context_size, std::move(stop_ids));
  EXPECT_TRUE(session.has_value()) << session.status().message();
  return *std::move(session);
}

// Greedy continuation by rerunning the whole sequence on a fresh cache for
// every token: no cache reuse to get wrong.
std::vector<TokenId> ReferenceGreedy(DecoderLM& model, std::vector<TokenId> tokens, int count) {
  const auto vocab = static_cast<std::size_t>(model.config().vocab_size);
  std::vector<TokenId> out;
  for (int i = 0; i < count; ++i) {
    Expected<KvCache> cache = model.NewCache(64);
    EXPECT_TRUE(cache.has_value());
    std::vector<float> logits(vocab);
    EXPECT_TRUE(model.Forward(tokens, *cache, logits).ok());
    const auto best =
        static_cast<TokenId>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    out.push_back(best);
    tokens.push_back(best);
  }
  return out;
}

std::vector<TokenId> Generate(Session& session, const std::vector<TokenId>& prompt, int max_tokens,
                              StopReason expected_reason = StopReason::kMaxTokens) {
  std::vector<TokenId> out;
  Expected<StopReason> reason = session.Generate(prompt, max_tokens, [&](TokenId t) {
    out.push_back(t);
    return true;
  });
  EXPECT_TRUE(reason.has_value()) << reason.status().message();
  EXPECT_EQ(reason.value_or(StopReason::kCallerStopped), expected_reason);
  return out;
}

const std::vector<TokenId> kPrompt = {1, 17, 33, 9, 48};

TEST(SessionTest, GreedyMatchesRerunningFromScratch) {
  DecoderLM model = LoadModel();
  Session session = MakeSession(model);
  EXPECT_EQ(Generate(session, kPrompt, 8), ReferenceGreedy(model, kPrompt, 8));
  EXPECT_EQ(session.stats().prompt_tokens, 5);
  EXPECT_EQ(session.stats().reused_tokens, 0);
  EXPECT_EQ(session.stats().generated_tokens, 8);
  // The last token is sampled but not yet run.
  EXPECT_EQ(session.cached_tokens().size(), 5u + 7u);
}

TEST(SessionTest, ReusesTheCachedPrefixOfTheNextPrompt) {
  DecoderLM model = LoadModel();
  Session session = MakeSession(model);
  std::vector<TokenId> context = kPrompt;
  const std::vector<TokenId> first = Generate(session, context, 4);
  context.insert(context.end(), first.begin(), first.end());
  context.insert(context.end(), {5, 6});
  EXPECT_EQ(Generate(session, context, 4), ReferenceGreedy(model, context, 4));
  EXPECT_EQ(session.stats().reused_tokens, 5 + 3);
  EXPECT_EQ(session.stats().prompt_tokens, 1 + 2);

  // A prompt that diverges early drops the rest of the cache.
  std::vector<TokenId> other = {1, 17, 40};
  EXPECT_EQ(Generate(session, other, 3), ReferenceGreedy(model, other, 3));
  EXPECT_EQ(session.stats().reused_tokens, 2);

  // A prompt the cache already holds reruns its last token.
  other = {1, 17};
  EXPECT_EQ(Generate(session, other, 3), ReferenceGreedy(model, other, 3));
  EXPECT_EQ(session.stats().reused_tokens, 1);
}

TEST(SessionTest, StopsAtStopTokensWithoutReportingThem) {
  DecoderLM model = LoadModel();
  const std::vector<TokenId> expected = ReferenceGreedy(model, kPrompt, 16);
  // The first token that differs from every token before it.
  std::size_t stop = 1;
  while (std::find(expected.begin(), expected.begin() + stop, expected[stop]) !=
         expected.begin() + stop) {
    ++stop;
    ASSERT_LT(stop, expected.size());
  }
  Session session = MakeSession(model, 64, {expected[stop]});
  const std::vector<TokenId> out = Generate(session, kPrompt, 20, StopReason::kStopToken);
  EXPECT_EQ(out, std::vector<TokenId>(expected.begin(), expected.begin() + stop));
  EXPECT_EQ(session.stats().generated_tokens, static_cast<std::int64_t>(stop));
}

TEST(SessionTest, CallerAndContextLimitsStopGeneration) {
  DecoderLM model = LoadModel();
  // Capacity rounds up to whole pages of 16 tokens.
  Session session = MakeSession(model, 16);
  ASSERT_EQ(session.context_size(), 16);
  int calls = 0;
  Expected<StopReason> reason = session.Generate(kPrompt, 10, [&](TokenId) { return ++calls < 2; });
  EXPECT_EQ(reason.value_or(StopReason::kMaxTokens), StopReason::kCallerStopped);
  EXPECT_EQ(calls, 2);

  // Sixteen slots hold the five prompt tokens and eleven generated ones; the
  // twelfth is sampled from the last slot's logits.
  EXPECT_EQ(Generate(session, kPrompt, 20, StopReason::kContextFull).size(), 12u);
  EXPECT_EQ(session.cached_tokens().size(), 16u);
}

TEST(SessionTest, RejectsBadRequests) {
  DecoderLM model = LoadModel();
  Session session = MakeSession(model, 16);
  const std::vector<TokenId> too_long(17, 1);
  const auto ignore = [](TokenId) { return true; };
  EXPECT_EQ(session.Generate({}, 4, ignore).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(session.Generate(kPrompt, 0, ignore).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(session.Generate(too_long, 4, ignore).status().code(), StatusCode::kOutOfRange);
  EXPECT_EQ(session.Generate(std::vector<TokenId>{1, 999}, 4, ignore).status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(Session::Create(model, {.top_p = 0.0f}, 4, {}).status().code(),
            StatusCode::kInvalidArgument);
}

TEST(SessionTest, CacheDtypeIsSelectable) {
  DecoderLM model = LoadModel();
  for (DType dtype : {DType::kF32, DType::kF16, DType::kI8}) {
    Expected<Session> session = Session::Create(model, {.temperature = 0.0f}, 32, {}, dtype);
    ASSERT_TRUE(session.has_value()) << session.status().message();
    EXPECT_EQ(Generate(*session, kPrompt, 6).size(), 6u) << DTypeName(dtype);
  }
  EXPECT_EQ(Session::Create(model, {}, 32, {}, DType::kI32).status().code(),
            StatusCode::kInvalidArgument);
}

TEST(SessionTest, ResetForgetsTheContext) {
  DecoderLM model = LoadModel();
  Session session = MakeSession(model);
  Generate(session, kPrompt, 3);
  session.Reset();
  EXPECT_TRUE(session.cached_tokens().empty());
  EXPECT_EQ(Generate(session, kPrompt, 3), ReferenceGreedy(model, kPrompt, 3));
  EXPECT_EQ(session.stats().reused_tokens, 0);
}

constexpr char kOtherModel[] = "rml/llm/testdata/models/llama.gguf";

struct Reply {
  std::vector<TokenId> tokens;
  std::vector<TokenId> cached;
  GenerationStats stats;
};

// Two turns, so the second starts from caches the first one cut back.
Reply TwoTurns(DecoderLM& model, const SamplerConfig& sampler, SpeculationConfig speculation) {
  Expected<Session> session =
      Session::Create(model, sampler, 128, {}, DType::kF16, std::move(speculation));
  EXPECT_TRUE(session.has_value()) << session.status().message();
  std::vector<TokenId> context = {1, 17, 33, 9, 48, 17, 33};
  Reply reply;
  for (const std::int64_t length : {23, 40}) {
    const std::vector<TokenId> out = Generate(*session, context, static_cast<int>(length));
    context.insert(context.end(), out.begin(), out.end());
    context.insert(context.end(), {5, 6, 17});
    reply.tokens.insert(reply.tokens.end(), out.begin(), out.end());
    reply.stats.passes += session->stats().passes;
    reply.stats.drafted_tokens += session->stats().drafted_tokens;
    reply.stats.accepted_tokens += session->stats().accepted_tokens;
    EXPECT_EQ(session->stats().generated_tokens, length);
    EXPECT_EQ(session->stats().passes + session->stats().accepted_tokens, length - 1);
  }
  reply.cached.assign(session->cached_tokens().begin(), session->cached_tokens().end());
  return reply;
}

TEST(SpeculationTest, NeverChangesTheReply) {
  DecoderLM model = LoadModel();
  DecoderLM same = LoadModel();
  Expected<DecoderLM> other = DecoderLM::Load(kOtherModel);
  ASSERT_TRUE(other.has_value());
  for (const SamplerConfig& sampler :
       {SamplerConfig{.temperature = 0.0f}, SamplerConfig{.temperature = 0.9f, .seed = 7},
        SamplerConfig{.temperature = 0.3f, .top_k = 5, .repetition_penalty = 1.2f, .seed = 3}}) {
    const Reply plain = TwoTurns(model, sampler, {});
    EXPECT_EQ(plain.stats.drafted_tokens, 0);
    for (DecoderLM* draft : {static_cast<DecoderLM*>(nullptr), &same, &*other}) {
      for (std::int64_t max_draft : {1, 4, 32}) {
        const Reply reply = TwoTurns(model, sampler, {max_draft, [draft] { return draft; }});
        EXPECT_EQ(reply.tokens, plain.tokens) << max_draft;
        EXPECT_EQ(reply.cached, plain.cached) << max_draft;
      }
    }
  }
}

TEST(SpeculationTest, ARepetitiveReplyTakesFewerPasses) {
  DecoderLM model = LoadModel();
  // A run of one token is what a lookup guesses best; the penalty-free toy
  // model falls into such loops when it decodes greedily for long enough.
  Expected<Session> session =
      Session::Create(model, {.temperature = 0.0f}, 512, {}, DType::kF16, {8, nullptr});
  ASSERT_TRUE(session.has_value());
  EXPECT_EQ(Generate(*session, kPrompt, 400).size(), 400u);
  EXPECT_GT(session->stats().accepted_tokens, 0);
  EXPECT_LT(session->stats().passes, 399);
}

TEST(SpeculationTest, StopsWhereThePlainLoopWould) {
  DecoderLM model = LoadModel();
  Expected<Session> plain = Session::Create(model, {.temperature = 0.0f}, 32, {});
  Expected<Session> guessing =
      Session::Create(model, {.temperature = 0.0f}, 32, {}, DType::kF16, {8, nullptr});
  ASSERT_TRUE(plain.has_value() && guessing.has_value());
  EXPECT_EQ(Generate(*guessing, kPrompt, 100, StopReason::kContextFull),
            Generate(*plain, kPrompt, 100, StopReason::kContextFull));
  EXPECT_EQ(guessing->cached_tokens().size(), 32u);
}

TEST(SpeculationTest, RejectsBadConfigs) {
  DecoderLM model = LoadModel();
  EXPECT_EQ(Session::Create(model, {}, 32, {}, DType::kF16, {-1, nullptr}).status().code(),
            StatusCode::kInvalidArgument);
}

TEST(SessionTest, RestoresWhatAnotherSessionSaved) {
  const std::string directory = testing::TempDir() + "/generation_store";
  std::filesystem::remove_all(directory);
  DecoderLM model = LoadModel();
  Expected<PrefixStore> store = PrefixStore::Open(directory, model.Fingerprint());
  ASSERT_TRUE(store.has_value());
  std::vector<TokenId> prompt;
  for (TokenId t = 0; t < 90; ++t) prompt.push_back(1 + (t * 7) % 60);

  Session first = MakeSession(model, 128);
  Generate(first, prompt, 3);
  ASSERT_TRUE(first.Save(*store).ok());

  prompt[80] = 3;
  Session plain = MakeSession(model, 128);
  Session second = MakeSession(model, 128);
  ASSERT_TRUE(second.Restore(prompt, *store).ok());
  EXPECT_EQ(second.cached_tokens().size(), 80u);
  EXPECT_EQ(Generate(second, prompt, 8), Generate(plain, prompt, 8));
  EXPECT_EQ(second.stats().reused_tokens, 80);
}

}  // namespace
}  // namespace rml::llm

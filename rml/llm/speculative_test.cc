#include "rml/llm/speculative.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/generation.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

constexpr char kDir[] = "rml/llm/testdata/models/";

DecoderLM Load(const char* file) {
  Expected<DecoderLM> model = DecoderLM::Load(std::string(kDir) + file);
  EXPECT_TRUE(model.has_value()) << model.status().message();
  return *std::move(model);
}

template <typename S>
std::vector<TokenId> Generate(S& session, const std::vector<TokenId>& prompt, int max_tokens,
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

Session MakeSession(DecoderLM& model, std::int64_t context_size,
                    std::vector<TokenId> stop_ids = {}) {
  Expected<Session> session =
      Session::Create(model, {.temperature = 0.0f}, context_size, std::move(stop_ids));
  EXPECT_TRUE(session.has_value()) << session.status().message();
  return *std::move(session);
}

SpeculativeSession MakeSpeculative(DecoderLM& target, DecoderLM& draft, const SamplerConfig& config,
                                   std::int64_t context_size, std::int64_t num_draft,
                                   std::vector<TokenId> stop_ids = {}) {
  Expected<SpeculativeSession> session = SpeculativeSession::Create(
      target, draft, config, context_size, num_draft, std::move(stop_ids));
  EXPECT_TRUE(session.has_value()) << session.status().message();
  return *std::move(session);
}

const std::vector<TokenId> kPrompt = {1, 17, 33, 9, 48};

TEST(AcceptOrResampleTest, KeptTokensFollowTheTargetDistribution) {
  const std::vector<float> p = {0.1f, 0.6f, 0.0f, 0.3f};
  const std::vector<float> q = {0.4f, 0.1f, 0.3f, 0.2f};
  Expected<Sampler> sampler = Sampler::Create({.seed = 3}, 4);
  ASSERT_TRUE(sampler.has_value());
  constexpr int kDraws = 40000;
  std::vector<double> freq(4);
  int accepted_count = 0;
  for (int i = 0; i < kDraws; ++i) {
    std::vector<float> scratch = q;
    const TokenId drafted = sampler->Draw(q);
    bool accepted = false;
    const TokenId token = internal::AcceptOrResample(p, scratch, drafted, *sampler, accepted);
    freq[static_cast<std::size_t>(token)] += 1.0 / kDraws;
    accepted_count += accepted ? 1 : 0;
  }
  for (std::size_t i = 0; i < p.size(); ++i) {
    EXPECT_NEAR(freq[i], p[i], 0.01) << i;
  }
  // Acceptance is sum_x min(p(x), q(x)) = 0.1 + 0.1 + 0 + 0.2.
  EXPECT_NEAR(static_cast<double>(accepted_count) / kDraws, 0.4, 0.01);
}

TEST(AcceptOrResampleTest, KeepsATokenTheTargetLikesMore) {
  const std::vector<float> p = {0.0f, 1.0f};
  std::vector<float> q = {0.5f, 0.5f};
  Expected<Sampler> sampler = Sampler::Create({}, 2);
  ASSERT_TRUE(sampler.has_value());
  bool accepted = false;
  EXPECT_EQ(internal::AcceptOrResample(p, q, 1, *sampler, accepted), 1);
  EXPECT_TRUE(accepted);
  EXPECT_EQ(internal::AcceptOrResample(p, q, 0, *sampler, accepted), 1);
  EXPECT_FALSE(accepted);
}

class SpeculativeGreedyTest : public testing::TestWithParam<std::int64_t> {};

TEST_P(SpeculativeGreedyTest, MatchesTheTargetAlone) {
  DecoderLM target = Load("qwen2.gguf");
  DecoderLM draft = Load("llama.gguf");
  Session plain = MakeSession(target, 64);
  SpeculativeSession fast = MakeSpeculative(target, draft, {.temperature = 0.0f}, 64, GetParam());
  EXPECT_EQ(Generate(fast, kPrompt, 24), Generate(plain, kPrompt, 24));
  EXPECT_EQ(fast.stats().generated_tokens, 24);
  EXPECT_LE(fast.stats().accepted_tokens, fast.stats().drafted_tokens);

  // A follow-up reuses the cached prefix and still matches.
  std::vector<TokenId> follow_up = kPrompt;
  follow_up.insert(follow_up.end(), {4, 8, 15});
  EXPECT_EQ(Generate(fast, follow_up, 10), Generate(plain, follow_up, 10));
}

INSTANTIATE_TEST_SUITE_P(DraftLengths, SpeculativeGreedyTest, testing::Values(1, 3, 5, 8));

TEST(SpeculativeTest, ADraftEqualToTheTargetIsAlwaysAccepted) {
  DecoderLM target = Load("qwen2.gguf");
  DecoderLM draft = Load("qwen2.gguf");
  SpeculativeSession session =
      MakeSpeculative(target, draft, {.temperature = 0.8f, .seed = 5}, 64, 4);
  EXPECT_EQ(Generate(session, kPrompt, 40).size(), 40u);
  const SpeculativeStats& stats = session.stats();
  // p and q agree up to batched-versus-single rounding, so nearly every draft
  // is kept and most rounds yield k + 1 tokens.
  EXPECT_GE(stats.accepted_tokens, stats.drafted_tokens * 9 / 10);
  EXPECT_LT(stats.rounds, 20);
}

TEST(SpeculativeTest, StopsLikeTheTargetAlone) {
  DecoderLM target = Load("qwen2.gguf");
  DecoderLM draft = Load("llama.gguf");
  Session reference = MakeSession(target, 64);
  const std::vector<TokenId> greedy = Generate(reference, kPrompt, 12);
  const TokenId stop = greedy[6];
  std::size_t first_stop = 0;
  while (greedy[first_stop] != stop) {
    ++first_stop;
  }

  Session plain = MakeSession(target, 64, {stop});
  SpeculativeSession fast = MakeSpeculative(target, draft, {.temperature = 0.0f}, 64, 4, {stop});
  const std::vector<TokenId> expected = Generate(plain, kPrompt, 12, StopReason::kStopToken);
  EXPECT_EQ(expected.size(), first_stop);
  EXPECT_EQ(Generate(fast, kPrompt, 12, StopReason::kStopToken), expected);

  // Context full: sixteen slots as in the plain session's test.
  Session small_plain = MakeSession(target, 16);
  SpeculativeSession small_fast = MakeSpeculative(target, draft, {.temperature = 0.0f}, 16, 4);
  const std::vector<TokenId> full = Generate(small_plain, kPrompt, 20, StopReason::kContextFull);
  EXPECT_EQ(full.size(), 12u);
  EXPECT_EQ(Generate(small_fast, kPrompt, 20, StopReason::kContextFull), full);

  SpeculativeSession unstopped = MakeSpeculative(target, draft, {.temperature = 0.0f}, 64, 4);
  std::vector<TokenId> context = kPrompt;
  Expected<StopReason> reason = unstopped.Generate(kPrompt, 10, [&](TokenId t) {
    context.push_back(t);
    return context.size() < kPrompt.size() + 3;
  });
  EXPECT_EQ(reason.value_or(StopReason::kMaxTokens), StopReason::kCallerStopped);
  ASSERT_EQ(context.size(), kPrompt.size() + 3);
  // Continuing from where the caller stopped reuses the cache and picks up
  // the same greedy text.
  EXPECT_EQ(Generate(unstopped, context, 4),
            std::vector<TokenId>(greedy.begin() + 3, greedy.begin() + 7));
}

TEST(SpeculativeTest, RejectsBadRequests) {
  DecoderLM target = Load("qwen2.gguf");
  DecoderLM draft = Load("llama.gguf");
  EXPECT_EQ(SpeculativeSession::Create(target, draft, {}, 16, 0, {}).status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(SpeculativeSession::Create(target, draft, {.top_p = 0.0f}, 16, 2, {}).status().code(),
            StatusCode::kInvalidArgument);
  SpeculativeSession session = MakeSpeculative(target, draft, {}, 8, 2);
  const auto ignore = [](TokenId) { return true; };
  EXPECT_EQ(session.Generate({}, 4, ignore).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(session.Generate(kPrompt, 0, ignore).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(session.Generate(std::vector<TokenId>(200, 1), 4, ignore).status().code(),
            StatusCode::kOutOfRange);
}

}  // namespace
}  // namespace rml::llm

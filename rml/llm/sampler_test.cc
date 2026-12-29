#include "rml/llm/sampler.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/status.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

Sampler Make(const SamplerConfig& config, std::int64_t vocab) {
  Expected<Sampler> sampler = Sampler::Create(config, vocab);
  EXPECT_TRUE(sampler.has_value()) << sampler.status().message();
  return *std::move(sampler);
}

// Logits whose softmax is `probs`.
std::vector<float> LogitsFor(const std::vector<double>& probs) {
  std::vector<float> logits;
  for (double p : probs) {
    logits.push_back(static_cast<float>(std::log(p)));
  }
  return logits;
}

std::vector<double> Frequencies(Sampler& sampler, const std::vector<float>& logits, int draws) {
  std::vector<double> counts(logits.size());
  for (int i = 0; i < draws; ++i) {
    counts[static_cast<std::size_t>(sampler.Sample(logits, {}))] += 1.0;
  }
  for (double& c : counts) {
    c /= draws;
  }
  return counts;
}

constexpr int kDraws = 40000;
// Four standard deviations of a frequency near 0.5 over kDraws draws.
constexpr double kFrequencyTolerance = 0.01;

const std::vector<double> kProbs = {0.05, 0.5, 0.15, 0.3};

TEST(SamplerTest, GreedyTakesTheArgMaxWithTiesToTheLowestId) {
  Sampler sampler = Make({.temperature = 0.0f}, 4);
  EXPECT_EQ(sampler.Sample(std::vector<float>{1, 3, 2, 0}, {}), 1);
  EXPECT_EQ(sampler.Sample(std::vector<float>{1, 3, 3, 0}, {}), 1);
  EXPECT_EQ(sampler.Sample(std::vector<float>{-5, -1, -2, -1}, {}), 1);
}

TEST(SamplerTest, UnfilteredSamplingMatchesTheSoftmax) {
  Sampler sampler = Make({.seed = 7}, 4);
  const std::vector<double> freq = Frequencies(sampler, LogitsFor(kProbs), kDraws);
  for (std::size_t i = 0; i < kProbs.size(); ++i) {
    EXPECT_NEAR(freq[i], kProbs[i], kFrequencyTolerance) << i;
  }
}

TEST(SamplerTest, TemperatureSharpensAndFlattens) {
  // p^(1/T) renormalized: T = 0.5 squares the probabilities.
  Sampler sharp = Make({.temperature = 0.5f, .seed = 1}, 4);
  const std::vector<double> freq = Frequencies(sharp, LogitsFor(kProbs), kDraws);
  double total = 0.0;
  for (double p : kProbs) {
    total += p * p;
  }
  for (std::size_t i = 0; i < kProbs.size(); ++i) {
    EXPECT_NEAR(freq[i], kProbs[i] * kProbs[i] / total, kFrequencyTolerance) << i;
  }

  Sampler flat = Make({.temperature = 1000.0f, .seed = 2}, 4);
  for (double f : Frequencies(flat, LogitsFor(kProbs), kDraws)) {
    EXPECT_NEAR(f, 0.25, kFrequencyTolerance);
  }
}

TEST(SamplerTest, TopKKeepsTheBestK) {
  Sampler sampler = Make({.top_k = 2, .seed = 3}, 4);
  const std::vector<double> freq = Frequencies(sampler, LogitsFor(kProbs), kDraws);
  EXPECT_EQ(freq[0], 0.0);
  EXPECT_EQ(freq[2], 0.0);
  EXPECT_NEAR(freq[1], 0.5 / 0.8, kFrequencyTolerance);
  EXPECT_NEAR(freq[3], 0.3 / 0.8, kFrequencyTolerance);

  Sampler one = Make({.temperature = 5.0f, .top_k = 1, .seed = 4}, 4);
  EXPECT_EQ(Frequencies(one, LogitsFor(kProbs), 100)[1], 1.0);
}

TEST(SamplerTest, TopPKeepsTheSmallestNucleusReachingP) {
  // Sorted: 0.5, 0.3, 0.15, 0.05. p = 0.75 is reached by the first two,
  // p = 0.85 needs the third.
  Sampler two = Make({.top_p = 0.75f, .seed = 5}, 4);
  std::vector<double> freq = Frequencies(two, LogitsFor(kProbs), kDraws);
  EXPECT_EQ(freq[0], 0.0);
  EXPECT_EQ(freq[2], 0.0);
  EXPECT_NEAR(freq[1], 0.5 / 0.8, kFrequencyTolerance);

  Sampler three = Make({.top_p = 0.85f, .seed = 6}, 4);
  freq = Frequencies(three, LogitsFor(kProbs), kDraws);
  EXPECT_EQ(freq[0], 0.0);
  EXPECT_NEAR(freq[2], 0.15 / 0.95, kFrequencyTolerance);

  Sampler tiny = Make({.top_p = 0.01f, .seed = 7}, 4);
  EXPECT_EQ(Frequencies(tiny, LogitsFor(kProbs), 100)[1], 1.0);
}

TEST(SamplerTest, MinPKeepsTokensNearTheBest) {
  // Relative to the best (0.5): 0.3 is 0.6, 0.15 is 0.3, 0.05 is 0.1.
  Sampler sampler = Make({.min_p = 0.5f, .seed = 8}, 4);
  const std::vector<double> freq = Frequencies(sampler, LogitsFor(kProbs), kDraws);
  EXPECT_EQ(freq[0], 0.0);
  EXPECT_EQ(freq[2], 0.0);
  EXPECT_NEAR(freq[3], 0.3 / 0.8, kFrequencyTolerance);
}

TEST(SamplerTest, FiltersCompose) {
  // top_k = 3 drops 0.05; top_p = 0.9 of the rest keeps 0.5 and 0.3 (0.8 of
  // 0.95 is under 0.9, so 0.15 stays too); min_p = 0.4 then drops 0.15.
  Sampler sampler = Make({.top_k = 3, .top_p = 0.9f, .min_p = 0.4f, .seed = 9}, 4);
  const std::vector<double> freq = Frequencies(sampler, LogitsFor(kProbs), kDraws);
  EXPECT_EQ(freq[0], 0.0);
  EXPECT_EQ(freq[2], 0.0);
  EXPECT_NEAR(freq[1], 0.5 / 0.8, kFrequencyTolerance);
}

TEST(SamplerTest, DistributionIsWhatSampleDrawsFrom) {
  Sampler sampler = Make({.top_k = 3, .top_p = 0.9f, .min_p = 0.4f}, 4);
  std::vector<float> probs(4);
  sampler.Distribution(LogitsFor(kProbs), {}, probs);
  EXPECT_EQ(probs[0], 0.0f);
  EXPECT_EQ(probs[2], 0.0f);
  EXPECT_NEAR(probs[1], 0.5 / 0.8, 1e-6);
  EXPECT_NEAR(probs[3], 0.3 / 0.8, 1e-6);

  Sampler greedy = Make({.temperature = 0.0f}, 4);
  greedy.Distribution(std::vector<float>{1, 3, 3, 0}, {}, probs);
  EXPECT_EQ(probs, (std::vector<float>{0, 1, 0, 0}));
}

TEST(SamplerTest, DrawFollowsUnnormalizedWeights) {
  Sampler sampler = Make({.seed = 11}, 4);
  const std::vector<float> weights = {0.0f, 2.0f, 1.0f, 1.0f};
  std::vector<double> freq(4);
  for (int i = 0; i < kDraws; ++i) {
    freq[static_cast<std::size_t>(sampler.Draw(weights))] += 1.0 / kDraws;
  }
  EXPECT_EQ(freq[0], 0.0);
  EXPECT_NEAR(freq[1], 0.5, kFrequencyTolerance);
  EXPECT_NEAR(freq[2], 0.25, kFrequencyTolerance);
  EXPECT_NEAR(freq[3], 0.25, kFrequencyTolerance);
}

TEST(SamplerTest, RepetitionPenaltyDividesPositiveAndMultipliesNegativeLogitsOnce) {
  Sampler sampler = Make({.temperature = 0.0f, .repetition_penalty = 2.0f}, 4);
  // 3 / 2 = 1.5 falls below 2; repeating token 1 must not divide it twice.
  EXPECT_EQ(sampler.Sample(std::vector<float>{0, 3, 2, -9}, std::vector<TokenId>{1}), 2);
  EXPECT_EQ(sampler.Sample(std::vector<float>{0, 3, 1.4f, -9}, std::vector<TokenId>{1, 1}), 1);
  // -1 * 2 = -2 falls below -1.5.
  EXPECT_EQ(sampler.Sample(std::vector<float>{-1, -1.5f, -3, -9}, std::vector<TokenId>{0}), 1);
}

TEST(SamplerTest, RepetitionPenaltyOnlySeesTheWindow) {
  Sampler sampler = Make({.temperature = 0.0f, .repetition_penalty = 2.0f, .penalty_window = 2}, 4);
  EXPECT_EQ(sampler.Sample(std::vector<float>{0, 3, 2, 0}, std::vector<TokenId>{1, 0, 3}), 1);
  EXPECT_EQ(sampler.Sample(std::vector<float>{0, 3, 2, 0}, std::vector<TokenId>{0, 1, 3}), 2);
}

TEST(SamplerTest, SameSeedSameTokens) {
  Sampler a = Make({.top_k = 3, .seed = 42}, 4);
  Sampler b = Make({.top_k = 3, .seed = 42}, 4);
  Sampler c = Make({.top_k = 3, .seed = 43}, 4);
  const std::vector<float> logits = LogitsFor(kProbs);
  bool differs = false;
  for (int i = 0; i < 100; ++i) {
    const TokenId token = a.Sample(logits, {});
    EXPECT_EQ(b.Sample(logits, {}), token);
    differs = differs || c.Sample(logits, {}) != token;
  }
  EXPECT_TRUE(differs);
}

TEST(SamplerTest, SurvivesLogitsThatAreNotFinite) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const SamplerConfig config{.temperature = 0.7f, .top_k = 40, .top_p = 0.95f, .min_p = 0.05f};
  std::vector<float> mixed(200);
  for (std::size_t i = 0; i < mixed.size(); ++i) {
    mixed[i] = i % 3 == 0 ? nan : static_cast<float>(i);
  }
  for (const std::vector<float>& logits :
       {mixed, std::vector<float>(200, nan), std::vector<float>(200, inf),
        std::vector<float>(200, -inf)}) {
    Sampler sampler = Make(config, 200);
    const TokenId token = sampler.Sample(logits, {});
    EXPECT_GE(token, 0);
    EXPECT_LT(token, 200);
  }
  EXPECT_EQ(Make({.temperature = 0.0f}, 3).Sample(std::vector<float>{nan, 1, 2}, {}), 2);
}

TEST(SamplerTest, RejectsBadConfigs) {
  const auto code = [](const SamplerConfig& config, std::int64_t vocab = 4) {
    return Sampler::Create(config, vocab).status().code();
  };
  EXPECT_EQ(code({}, 0), StatusCode::kInvalidArgument);
  EXPECT_EQ(code({.temperature = -1.0f}), StatusCode::kInvalidArgument);
  EXPECT_EQ(code({.temperature = NAN}), StatusCode::kInvalidArgument);
  EXPECT_EQ(code({.top_k = -1}), StatusCode::kInvalidArgument);
  EXPECT_EQ(code({.top_p = 0.0f}), StatusCode::kInvalidArgument);
  EXPECT_EQ(code({.top_p = 1.5f}), StatusCode::kInvalidArgument);
  EXPECT_EQ(code({.min_p = 1.0f}), StatusCode::kInvalidArgument);
  EXPECT_EQ(code({.repetition_penalty = 0.0f}), StatusCode::kInvalidArgument);
  EXPECT_EQ(code({.penalty_window = -1}), StatusCode::kInvalidArgument);
  EXPECT_TRUE(Sampler::Create({.top_k = 100}, 4).has_value());
}

TEST(SamplerDeathTest, ChecksSizesAndHistory) {
  Sampler sampler = Make({.repetition_penalty = 1.1f}, 4);
  EXPECT_DEATH(sampler.Sample(std::vector<float>{0, 1, 2}, {}), "");
  EXPECT_DEATH(sampler.Sample(std::vector<float>{0, 1, 2, 3}, std::vector<TokenId>{4}), "");
}

}  // namespace
}  // namespace rml::llm

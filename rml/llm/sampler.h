#ifndef RML_LLM_SAMPLER_H_
#define RML_LLM_SAMPLER_H_

// Turning next-token logits into a token: greedy decoding or sampling with
// the usual filters.
// https://rayaq.ca/ml-models/decoding
//
// The steps run in Hugging Face's order:
//
//   1. Repetition penalty (CTRL): each distinct recent token's logit is
//      divided by the penalty when positive and multiplied by it when
//      negative, so either way it becomes less likely.
//   2. Temperature: logits divided by T. T = 0 means greedy: the arg max,
//      ties to the lowest id, with no randomness.
//   3. Top-k: keep the k highest logits.
//   4. Top-p (nucleus): keep the smallest set of most likely tokens whose
//      probability reaches p.
//   5. Min-p: keep tokens at least min_p times as likely as the best one.
//   6. Draw from what is left, renormalized.
//
// Ties in logits rank by token id, so a seeded sampler is deterministic.

#include <cstdint>
#include <span>
#include <vector>

#include "rml/core/status.h"
#include "rml/llm/tokenizer.h"
#include "rml/random/philox.h"

namespace rml::llm {

struct SamplerConfig {
  float temperature = 1.0f;         // 0 is greedy.
  std::int64_t top_k = 0;           // 0 keeps every token.
  float top_p = 1.0f;               // 1 keeps every token.
  float min_p = 0.0f;               // 0 keeps every token.
  float repetition_penalty = 1.0f;  // 1 is off.
  // How many of the most recent tokens the penalty looks at; 0 means all.
  std::int64_t penalty_window = 64;
  std::uint64_t seed = 0;
};

class Sampler {
 public:
  // kInvalidArgument for a negative temperature or top_k, top_p outside
  // (0, 1], min_p outside [0, 1), a non-positive penalty or vocabulary.
  static Expected<Sampler> Create(const SamplerConfig& config, std::int64_t vocab_size);

  // Picks the next token from `logits` (vocab_size entries) given the tokens
  // so far. Uses preallocated scratch: no allocation per call.
  TokenId Sample(std::span<const float> logits, std::span<const TokenId> history);

  // The distribution Sample draws from, written densely to `probs`
  // (vocab_size entries, zero outside the kept tokens, summing to 1). Greedy
  // puts all the mass on the arg max.
  void Distribution(std::span<const float> logits, std::span<const TokenId> history,
                    std::span<float> probs);

  // A draw from `probs`, which need not be normalized but must have positive
  // mass, and a uniform draw from [0, 1), both from this sampler's stream.
  TokenId Draw(std::span<const float> probs);
  double Uniform() { return generator_.NextDouble(); }

  const SamplerConfig& config() const { return config_; }

 private:
  Sampler(const SamplerConfig& config, std::int64_t vocab_size);

  // Runs steps 1-5, leaving the kept tokens in candidates_[0, count) with
  // unnormalized probabilities in probs_ summing to `total`.
  std::int64_t Filter(std::span<const float> logits, std::span<const TokenId> history,
                      double& total);

  void ApplyRepetitionPenalty(std::span<const TokenId> history);
  // Ranks by logit, ties by the lower id.
  bool Better(TokenId a, TokenId b) const;

  SamplerConfig config_;
  random::Generator generator_;
  std::vector<float> logits_;
  std::vector<TokenId> candidates_;
  std::vector<float> probs_;
  std::vector<std::uint8_t> penalized_;
};

}  // namespace rml::llm

#endif  // RML_LLM_SAMPLER_H_

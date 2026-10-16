#ifndef RML_LLM_SPECULATIVE_H_
#define RML_LLM_SPECULATIVE_H_

// Speculative decoding: a small draft model guesses the next few tokens and
// the target model checks them all in one forward pass.
// https://rayaq.ca/ml-models/decoding
//
// Each round the draft samples k tokens x_1..x_k from its distributions
// q_1..q_k. The target runs the pending token and the k guesses as one batch,
// giving its distributions p_1..p_{k+1}. Guess i is kept with probability
// min(1, p_i(x_i) / q_i(x_i)); the first rejected one is replaced by a draw
// from max(0, p_i - q_i), renormalized, and the round ends. If every guess is
// kept, a bonus token comes from p_{k+1}. Each kept token is then distributed
// exactly as the target alone would sample it (Leviathan et al. 2023, Chen et
// al. 2023), so the draft changes the speed, never the output distribution;
// with greedy sampling the output is token for token the target's.
//
// A round costs k cheap draft steps and one target pass over k + 1 tokens,
// which on a memory-bound CPU costs little more than a pass over one, and
// yields between 1 and k + 1 tokens.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/generation.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {

struct SpeculativeStats {
  std::int64_t rounds = 0;
  std::int64_t drafted_tokens = 0;
  std::int64_t accepted_tokens = 0;  // Drafted tokens the target kept.
  std::int64_t generated_tokens = 0;
};

class SpeculativeSession {
 public:
  // `target` and `draft` must share a vocabulary and outlive the session.
  // Each round drafts up to `num_draft` tokens. InvalidArgument for
  // mismatched vocabularies or a non-positive num_draft.
  static Expected<SpeculativeSession> Create(DecoderLM& target, DecoderLM& draft,
                                             const SamplerConfig& sampler,
                                             std::int64_t context_size, std::int64_t num_draft,
                                             std::vector<TokenId> stop_ids,
                                             DType kv_dtype = DType::kF16);

  // As Session::Generate: reuses the cached prefix shared with `prompt`.
  Expected<StopReason> Generate(std::span<const TokenId> prompt, std::int64_t max_new_tokens,
                                const std::function<bool(TokenId)>& on_token);

  const SpeculativeStats& stats() const { return stats_; }
  void Reset();

 private:
  SpeculativeSession(DecoderLM& target, DecoderLM& draft, Sampler sampler, KvCache target_cache,
                     KvCache draft_cache, std::int64_t num_draft, std::vector<TokenId> stop_ids);

  bool IsStop(TokenId token) const;
  // Keeps the first `size` context tokens and drops cache entries past them.
  void TruncateContext(std::size_t size);
  // Drafts `num_draft` tokens (0 makes a plain target step), verifies them
  // and appends the tokens it settles on to the context.
  Status Round(std::int64_t num_draft);

  DecoderLM* target_;
  DecoderLM* draft_;
  Sampler sampler_;
  // The target cache holds every context token but the last, which the next
  // round feeds; the draft cache holds a prefix of the context.
  KvCache target_cache_;
  KvCache draft_cache_;
  std::int64_t num_draft_;
  std::vector<TokenId> stop_ids_;
  std::vector<TokenId> tokens_;
  std::vector<TokenId> drafted_;
  std::vector<float> draft_logits_;
  std::vector<float> target_logits_;  // (num_draft + 1) rows.
  std::vector<float> draft_probs_;    // num_draft rows.
  std::vector<float> target_probs_;
  SpeculativeStats stats_;
};

namespace internal {

// One verification step: keeps `drafted`, sampled from `q`, with probability
// min(1, p / q), else draws from max(0, p - q). Overwrites `q` with that
// residual. Returns the token and sets `accepted`.
TokenId AcceptOrResample(std::span<const float> p, std::span<float> q, TokenId drafted,
                         Sampler& sampler, bool& accepted);

}  // namespace internal

}  // namespace rml::llm

#endif  // RML_LLM_SPECULATIVE_H_

#ifndef RML_LLM_GENERATION_H_
#define RML_LLM_GENERATION_H_

// The autoregressive loop: run the prompt, then sample a token, feed it back
// and repeat.
// https://rayaq.ca/ml-models/autoregressive-models
//
// A Session keeps one conversation's KV cache between calls. Each call passes
// the whole context so far; the session finds how much of it the cache
// already holds and runs only the rest, so a chat turn costs its new tokens,
// not the whole history. With a PromptCache that holds between processes too.
//
// Each forward pass after the first runs the token just sampled together with
// guesses for the ones after it (rml/llm/drafter.h). Every token is still
// sampled from the model's logits given the tokens before it, with the same
// random numbers, and a guess counts only if it equals the sampled token. So
// guessing changes how many passes a reply takes, not the reply. Where the
// kernels round alike for any number of inputs (quant::HasPackedDots), logits
// match to the last bit; elsewhere f32 rounding can tip a near-tie.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/drafter.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/prompt_cache.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {

enum class StopReason {
  kStopToken,     // Sampled one of the stop ids; it is not reported.
  kMaxTokens,     // Reached max_new_tokens.
  kContextFull,   // The cache has no room for the next token.
  kCallerStopped  // The callback returned false.
};

struct GenerationStats {
  std::int64_t prompt_tokens = 0;  // Prompt tokens run this call.
  std::int64_t reused_tokens = 0;  // Prompt tokens already in the cache.
  std::int64_t generated_tokens = 0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  std::int64_t passes = 0;           // Forward passes after the prompt's.
  std::int64_t drafted_tokens = 0;   // Guesses checked in them.
  std::int64_t accepted_tokens = 0;  // Guesses that were right.
};

class Session {
 public:
  // A cache of `context_size` tokens of `kv_dtype` for `model`, which must
  // outlive the session. Generation ends at any of `stop_ids`.
  static Expected<Session> Create(DecoderLM& model, const SamplerConfig& sampler,
                                  std::int64_t context_size, std::vector<TokenId> stop_ids,
                                  DType kv_dtype = DType::kF16);

  // Guess repeated text from the context; on by default.
  void set_lookup(bool on) { lookup_on_ = on; }
  // Also guess with `draft`, a smaller model with the same vocabulary, which
  // must outlive the session, at most `max_guesses` tokens a pass.
  // InvalidArgument if the vocabulary sizes differ.
  Status SetDraftModel(DecoderLM& draft, std::int64_t max_guesses = 15,
                       DType kv_dtype = DType::kF16);
  // Look prompts up in `cache` and add every context to it. It must have been
  // opened for this session's model.
  void set_prompt_cache(PromptCache cache) { prompt_cache_ = std::move(cache); }
  // Of the last write to the prompt cache, whose failure stops nothing.
  const Status& prompt_cache_status() const { return prompt_cache_status_; }

  // Makes `prompt` the context, then samples up to `max_new_tokens` tokens,
  // passing each to `on_token` (return false to stop). InvalidArgument for an
  // empty prompt or a non-positive max_new_tokens; OutOfRange if the prompt
  // does not fit.
  Expected<StopReason> Generate(std::span<const TokenId> prompt, std::int64_t max_new_tokens,
                                const std::function<bool(TokenId)>& on_token);

  // The tokens whose keys and values are cached.
  std::span<const TokenId> cached_tokens() const { return tokens_; }
  std::int64_t context_size() const { return cache_.capacity(); }
  const GenerationStats& stats() const { return stats_; }
  void Reset();

 private:
  Session(DecoderLM& model, Sampler sampler, KvCache cache, std::vector<TokenId> stop_ids);

  bool IsStop(TokenId token) const;
  // Guesses for what follows tokens_ and `next`, at most `max`, in drafts_, if
  // checking them is likely to be faster than going on without.
  Status Draft(TokenId next, std::size_t max);
  Status DraftWithModel(std::size_t max);
  // Sets drafts_ to as many of lookup_'s guesses for what follows tokens_ as
  // make the time per reply token shortest, if that is the best way to go on.
  void AddLookup(std::size_t max);

  DecoderLM* model_;
  Sampler sampler_;
  KvCache cache_;
  std::vector<TokenId> stop_ids_;
  std::vector<TokenId> tokens_;
  std::vector<float> logits_;  // Of the last pass, a row per token it checked.
  std::vector<TokenId> drafts_;
  bool lookup_on_ = true;
  std::vector<TokenId> copies_;  // What lookup_ proposed.
  // Whether copies_ was proposed for the next token but not used: comparing it
  // with that token still tells how good such proposals are, for nothing.
  bool copies_unused_ = false;
  std::size_t first_copy_ = 0;  // Drafts from here on are lookup_'s.
  LookupDrafter lookup_;
  // The draft model's part: a copy of lookup_ that learns from its choices
  // within a pass, the tokens it is to check, and what it says of them.
  LookupDrafter probe_;
  std::vector<TokenId> checked_;
  std::vector<ModelDrafter::Guess> guesses_;
  std::vector<double> probabilities_;  // Of drafts_, by the draft model.
  // How often its guesses were right, and how often by its own account.
  double draft_right_ = 8.5;
  double draft_expected_ = 10.0;
  std::optional<ModelDrafter> draft_model_;
  std::size_t max_model_drafts_ = 0;
  PassTimes pass_times_;
  // A running average of the time per reply token when a draft model guesses.
  double drafted_reply_seconds_ = 0.0;
  std::optional<PromptCache> prompt_cache_;
  Status prompt_cache_status_;
  GenerationStats stats_;
};

}  // namespace rml::llm

#endif  // RML_LLM_GENERATION_H_

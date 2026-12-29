#ifndef RML_LLM_GENERATION_H_
#define RML_LLM_GENERATION_H_

// The autoregressive loop: run the prompt, then sample a token, feed it back
// and repeat.
// https://rayaq.ca/ml-models/autoregressive-models
//
// A Session keeps one conversation's KV cache between calls. Each call passes
// the whole context so far; the session finds how much of it the cache
// already holds and runs only the rest, so a chat turn costs its new tokens,
// not the whole history.
//
// With EnableDrafts, guesses at the coming tokens (rml/llm/draft.h) are run
// along with each sampled one and kept while sampling agrees with them. The
// sampler sees the same positions in the same order either way, so the reply
// is the one plain decoding gives, up to f32 rounding where a kernel's result
// depends on the batch (with AMX it does not).

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/draft.h"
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
  std::int64_t rounds = 0;     // Forward passes after the prompt's.
  double draft_seconds = 0.0;  // The part of decode_seconds spent guessing.
  std::int64_t drafted_tokens = 0;
  std::int64_t accepted_tokens = 0;  // Drafted tokens that were sampled.
};

class Session {
 public:
  // A cache of `context_size` tokens of `kv_dtype` for `model`, which must
  // outlive the session. Generation ends at any of `stop_ids`.
  static Expected<Session> Create(DecoderLM& model, const SamplerConfig& sampler,
                                  std::int64_t context_size, std::vector<TokenId> stop_ids,
                                  DType kv_dtype = DType::kF16);

  // Makes `prompt` the context, then samples up to `max_new_tokens` tokens,
  // passing each to `on_token` (return false to stop). InvalidArgument for an
  // empty prompt or a non-positive max_new_tokens; OutOfRange if the prompt
  // does not fit.
  Expected<StopReason> Generate(std::span<const TokenId> prompt, std::int64_t max_new_tokens,
                                const std::function<bool(TokenId)>& on_token);

  // Guesses up to `max_draft` tokens a pass by copying from the context and,
  // when `model` is not null, by asking that smaller model, which must share
  // the vocabulary and outlive the session. InvalidArgument for a max_draft
  // that is not positive or a model of another vocabulary.
  Status EnableDrafts(std::int64_t max_draft, DecoderLM* model = nullptr);

  // Looks prompts up in `cache` and stores contexts there when a call has run
  // enough new tokens to be worth keeping.
  void set_prompt_cache(PromptCache cache) { prompt_cache_ = std::move(cache); }

  // The tokens whose keys and values are cached.
  std::span<const TokenId> cached_tokens() const { return tokens_; }
  std::int64_t context_size() const { return cache_.capacity(); }
  const GenerationStats& stats() const { return stats_; }
  void Reset();

 private:
  Session(DecoderLM& model, Sampler sampler, KvCache cache, std::vector<TokenId> stop_ids);

  bool IsStop(TokenId token) const;
  // Fills draft_ with up to `room` guesses at what follows tokens_ and `token`.
  Status Guess(TokenId token, std::int64_t room);

  // Notes that a pass and its guessing took `seconds` for `tokens` of the reply.
  void RecordRound(std::int64_t tokens, double seconds);

  DecoderLM* model_;
  Sampler sampler_;
  KvCache cache_;
  std::vector<TokenId> stop_ids_;
  std::vector<TokenId> tokens_;
  // One row per token of the largest pass. Not cleared, as clearing 40 MB that
  // a short reply never writes takes longer than starting up.
  std::unique_ptr<float[]> logits_;
  std::size_t logits_size_;
  std::int64_t max_draft_ = 0;
  CopyDrafter copy_drafter_;
  std::optional<ModelDrafter> model_drafter_;
  DraftPlanner planner_;
  std::vector<TokenId> hint_;
  std::vector<TokenId> draft_;
  std::vector<double> chances_;     // That each of draft_ and all before are right.
  std::size_t draft_accepted_ = 0;  // Of the last draft.
  bool asked_model_ = false;        // model_drafter_ was run for the last draft.
  double model_saved_ = 0.0;        // Seconds model_drafter_ saved recently.
  std::int64_t model_pause_ = 0;    // Drafts to make without model_drafter_.
  bool copied_ = false;             // The last draft came from copy_drafter_.
  std::int64_t misses_ = 0;         // Copied drafts in a row with nothing right.
  std::vector<TokenId> pass_;       // The sampled token and the draft.
  std::optional<PromptCache> prompt_cache_;
  GenerationStats stats_;
};

}  // namespace rml::llm

#endif  // RML_LLM_GENERATION_H_

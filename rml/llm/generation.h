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
// With speculation on, a pass also checks guesses at the tokens after the one
// it was going to run (see drafter.h). Every token is still sampled from the
// model's own logits, in order, with the same random draws; a guess only
// decides whether those logits are already there. And
// those logits have the same bits however many tokens share a pass
// (DecoderLM::Forward), so the reply is exactly the plain loop's.

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/drafter.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/prefix_store.h"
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
  std::int64_t drafted_tokens = 0;   // Guesses checked, from either source,
  std::int64_t accepted_tokens = 0;  // and how many of them held.
};

struct SpeculationConfig {
  // The most guesses checked in one pass; 0 turns speculation off.
  std::int64_t max_draft = 0;
  // Called once, when a reply first wants a draft model: the model, sharing
  // the main one's vocabulary and outliving the session, or null for none.
  // Without a draft model guesses come from the text so far.
  std::function<DecoderLM*()> draft_model = nullptr;
};

class Session {
 public:
  // A cache of `context_size` tokens of `kv_dtype` for `model`, which must
  // outlive the session. Generation ends at any of `stop_ids`.
  static Expected<Session> Create(DecoderLM& model, const SamplerConfig& sampler,
                                  std::int64_t context_size, std::vector<TokenId> stop_ids,
                                  DType kv_dtype = DType::kF16, SpeculationConfig speculation = {});

  // Makes `prompt` the context, then samples up to `max_new_tokens` tokens,
  // passing each to `on_token` (return false to stop). InvalidArgument for an
  // empty prompt or a non-positive max_new_tokens; OutOfRange if the prompt
  // does not fit.
  Expected<StopReason> Generate(std::span<const TokenId> prompt, std::int64_t max_new_tokens,
                                const std::function<bool(TokenId)>& on_token);

  // Fills the cache with what `store` has of the start of `prompt`, before a
  // Generate with that prompt, and saves the cache for later sessions.
  Status Restore(std::span<const TokenId> prompt, const PrefixStore& store);
  Status Save(const PrefixStore& store) const { return store.Save(tokens_, cache_); }

  // The tokens whose keys and values are cached.
  std::span<const TokenId> cached_tokens() const { return tokens_; }
  std::int64_t context_size() const { return cache_.capacity(); }
  const GenerationStats& stats() const { return stats_; }
  void Reset();

 private:
  // The small model that drafts, with its own cache of a prefix of the text.
  struct Draft {
    DecoderLM* model;
    KvCache cache;
    std::vector<float> logits;
    double step_seconds = 0.0;  // Of a one-token pass, once measured.
  };

  Session(DecoderLM& model, Sampler sampler, KvCache cache, std::vector<TokenId> stop_ids,
          SpeculationConfig speculation);

  bool IsStop(TokenId token) const;
  // Fills guesses_ with up to `limit` tokens to follow tokens_.
  Status Guess(std::int64_t limit);
  void GuessFromText(std::int64_t limit);
  Status GuessFromDraft(std::int64_t limit);
  // Whether to run the draft model, which has to read the text it missed
  // first; loads it if need be.
  Expected<bool> DraftReady();

  DecoderLM* model_;
  Sampler sampler_;
  KvCache cache_;
  std::vector<TokenId> stop_ids_;
  std::vector<TokenId> tokens_;
  // One row per token of the largest pass, left uninitialized so that rows no
  // pass has needed cost no memory.
  std::size_t logits_size_;
  std::unique_ptr<float[]> logits_;
  GenerationStats stats_;

  // A guess and what it rests on: the length of the match a lookup guess
  // continues, or 0 and the draft model's probability.
  struct Guessed {
    TokenId token;
    std::int64_t match;
    float q;
  };
  SpeculationConfig speculation_;
  DraftPolicy policy_;
  std::vector<Guessed> guesses_;
  std::vector<double> chances_;  // That each guess holds if those before do.
  std::vector<TokenId> batch_;
  std::optional<Draft> draft_;
  double restore_seconds_ = 0.0;  // Counted as part of the next prompt.
  double draft_rate_ = 0.0;       // Tokens a second in passes the draft model fed.
  double plain_seconds_ = 0.0;    // Spent on passes without guesses this reply.
};

}  // namespace rml::llm

#endif  // RML_LLM_GENERATION_H_

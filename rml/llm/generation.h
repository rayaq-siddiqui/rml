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

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/kv_cache.h"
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

  // The tokens whose keys and values are cached.
  std::span<const TokenId> cached_tokens() const { return tokens_; }
  std::int64_t context_size() const { return cache_.capacity(); }
  const GenerationStats& stats() const { return stats_; }
  void Reset();

 private:
  Session(DecoderLM& model, Sampler sampler, KvCache cache, std::vector<TokenId> stop_ids);

  bool IsStop(TokenId token) const;

  DecoderLM* model_;
  Sampler sampler_;
  KvCache cache_;
  std::vector<TokenId> stop_ids_;
  std::vector<TokenId> tokens_;
  std::vector<float> logits_;
  GenerationStats stats_;
};

}  // namespace rml::llm

#endif  // RML_LLM_GENERATION_H_

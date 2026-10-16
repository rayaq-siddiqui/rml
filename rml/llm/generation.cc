#include "rml/llm/generation.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

double SecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

Expected<Session> Session::Create(DecoderLM& model, const SamplerConfig& sampler,
                                  std::int64_t context_size, std::vector<TokenId> stop_ids,
                                  DType kv_dtype) {
  RML_ASSIGN_OR_RETURN(Sampler s, Sampler::Create(sampler, model.config().vocab_size));
  RML_ASSIGN_OR_RETURN(KvCache cache, model.NewCache(context_size, kv_dtype));
  return Session(model, std::move(s), std::move(cache), std::move(stop_ids));
}

Session::Session(DecoderLM& model, Sampler sampler, KvCache cache, std::vector<TokenId> stop_ids)
    : model_(&model),
      sampler_(std::move(sampler)),
      cache_(std::move(cache)),
      stop_ids_(std::move(stop_ids)),
      logits_(static_cast<std::size_t>(model.config().vocab_size)) {
  tokens_.reserve(static_cast<std::size_t>(cache_.capacity()));
}

bool Session::IsStop(TokenId token) const {
  return std::find(stop_ids_.begin(), stop_ids_.end(), token) != stop_ids_.end();
}

void Session::Reset() {
  cache_.Clear();
  tokens_.clear();
  stats_ = {};
}

Expected<StopReason> Session::Generate(std::span<const TokenId> prompt, std::int64_t max_new_tokens,
                                       const std::function<bool(TokenId)>& on_token) {
  if (prompt.empty() || max_new_tokens <= 0) {
    return InvalidArgumentError("generate: needs a prompt and a positive max_new_tokens");
  }
  if (static_cast<std::int64_t>(prompt.size()) > cache_.capacity()) {
    return OutOfRangeError("generate: the prompt is longer than the context");
  }

  // Keep the cached prefix shared with the prompt, but always run at least
  // one token so there are logits to sample from.
  const auto shared = static_cast<std::size_t>(
      std::mismatch(tokens_.begin(), tokens_.end(), prompt.begin(), prompt.end()).first -
      tokens_.begin());
  const std::size_t reused = std::min(shared, prompt.size() - 1);
  cache_.Truncate(static_cast<std::int64_t>(reused));
  tokens_.resize(reused);

  stats_ = {};
  stats_.reused_tokens = static_cast<std::int64_t>(reused);
  stats_.prompt_tokens = static_cast<std::int64_t>(prompt.size() - reused);
  const auto prefill_start = std::chrono::steady_clock::now();
  RML_RETURN_IF_ERROR(model_->Forward(prompt.subspan(reused), cache_, logits_));
  tokens_.insert(tokens_.end(), prompt.begin() + static_cast<std::ptrdiff_t>(reused), prompt.end());
  stats_.prefill_seconds = SecondsSince(prefill_start);

  const auto decode_start = std::chrono::steady_clock::now();
  const auto finish = [&](StopReason reason) {
    stats_.decode_seconds = SecondsSince(decode_start);
    return reason;
  };
  for (;;) {
    const TokenId token = sampler_.Sample(logits_, tokens_);
    if (IsStop(token)) {
      return finish(StopReason::kStopToken);
    }
    ++stats_.generated_tokens;
    if (!on_token(token)) {
      return finish(StopReason::kCallerStopped);
    }
    if (stats_.generated_tokens == max_new_tokens) {
      return finish(StopReason::kMaxTokens);
    }
    if (cache_.size() == cache_.capacity()) {
      return finish(StopReason::kContextFull);
    }
    RML_RETURN_IF_ERROR(model_->Forward(std::span<const TokenId>(&token, 1), cache_, logits_));
    tokens_.push_back(token);
  }
}

}  // namespace rml::llm

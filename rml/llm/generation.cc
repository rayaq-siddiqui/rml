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

// The most guesses in one pass.
constexpr std::size_t kMaxDrafts = 63;
// A lookup this likely to be right is not worth asking a draft model about.
constexpr double kSureLookup = 0.5;
// A draft model stops when another guess would cost more than it is likely to
// save: its pass costs about a third of what a right guess is worth.
constexpr double kMinDraftChance = 0.3;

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
  drafts_.reserve(kMaxDrafts);
  tokens_.reserve(static_cast<std::size_t>(cache_.capacity()));
}

bool Session::IsStop(TokenId token) const {
  return std::find(stop_ids_.begin(), stop_ids_.end(), token) != stop_ids_.end();
}

void Session::Reset() {
  cache_.Clear();
  tokens_.clear();
  lookup_.Reset();
  if (draft_model_) draft_model_->Reset();
  stats_ = {};
}

Status Session::SetDraftModel(DecoderLM& draft, std::int64_t max_guesses, DType kv_dtype) {
  if (max_guesses <= 0) return InvalidArgumentError("generate: max_guesses must be positive");
  RML_ASSIGN_OR_RETURN(
      ModelDrafter drafter,
      ModelDrafter::Create(draft, model_->config().vocab_size, cache_.capacity(), kv_dtype));
  draft_model_ = std::move(drafter);
  max_model_drafts_ = static_cast<std::size_t>(max_guesses);
  return OkStatus();
}

Status Session::Draft(TokenId next, std::size_t max) {
  drafts_.clear();
  lookup_used_ = false;
  max = std::min(max, kMaxDrafts);
  if (max == 0 || (!lookup_on_ && !draft_model_)) return OkStatus();
  tokens_.push_back(next);
  Status status;
  if (lookup_on_) {
    lookup_.Draft(tokens_, std::min(max, lookup_.suggested_length()), drafts_);
    lookup_used_ = !drafts_.empty();
  }
  if (draft_model_ && (!lookup_used_ || lookup_.confidence() < kSureLookup)) {
    lookup_used_ = false;
    status =
        draft_model_->Draft(tokens_, std::min(max, max_model_drafts_), kMinDraftChance, drafts_);
  }
  tokens_.pop_back();
  return status;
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
  std::size_t reused = std::min(shared, prompt.size() - 1);
  cache_.Truncate(static_cast<std::int64_t>(reused));

  stats_ = {};
  const auto prefill_start = std::chrono::steady_clock::now();
  if (prompt_cache_) {
    reused = static_cast<std::size_t>(
        prompt_cache_->Restore(prompt.first(prompt.size() - 1), cache_, model_->thread_pool()));
  }
  tokens_.assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(reused));
  stats_.reused_tokens = static_cast<std::int64_t>(reused);
  stats_.prompt_tokens = static_cast<std::int64_t>(prompt.size() - reused);
  const auto vocab = static_cast<std::size_t>(model_->config().vocab_size);
  RML_RETURN_IF_ERROR(
      model_->Forward(prompt.subspan(reused), cache_, std::span(logits_).first(vocab)));
  tokens_.insert(tokens_.end(), prompt.begin() + static_cast<std::ptrdiff_t>(reused), prompt.end());
  stats_.prefill_seconds = SecondsSince(prefill_start);

  const auto decode_start = std::chrono::steady_clock::now();
  // tokens_ and the cache agree except for guesses past the end of tokens_.
  const auto finish = [&](StopReason reason) {
    stats_.decode_seconds = SecondsSince(decode_start);
    cache_.Truncate(static_cast<std::int64_t>(tokens_.size()));
    if (prompt_cache_) {
      prompt_cache_status_ = prompt_cache_->Save(tokens_, cache_, model_->thread_pool());
    }
    return reason;
  };
  drafts_.clear();
  std::size_t row = 0;  // Of logits_: the one that follows tokens_.
  while (true) {
    const TokenId token =
        sampler_.Sample(std::span<const float>(logits_).subspan(row * vocab, vocab), tokens_);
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
    if (static_cast<std::int64_t>(tokens_.size()) == cache_.capacity()) {
      return finish(StopReason::kContextFull);
    }
    if (row < drafts_.size() && drafts_[row] == token) {
      tokens_.push_back(token);
      ++stats_.accepted_tokens;
      ++row;
      continue;
    }

    cache_.Truncate(static_cast<std::int64_t>(tokens_.size()));
    if (lookup_used_) lookup_.Observe(row, token);
    const std::int64_t room = std::min(cache_.capacity() - cache_.size() - 1,
                                       max_new_tokens - stats_.generated_tokens - 1);
    RML_RETURN_IF_ERROR(Draft(token, static_cast<std::size_t>(room)));
    const std::size_t rows = drafts_.size() + 1;
    if (logits_.size() < rows * vocab) logits_.resize(rows * vocab);
    TokenId batch[kMaxDrafts + 1];
    batch[0] = token;
    std::copy(drafts_.begin(), drafts_.end(), batch + 1);
    RML_RETURN_IF_ERROR(model_->Forward({batch, rows}, cache_,
                                        std::span(logits_).first(rows * vocab),
                                        /*all_logits=*/true));
    tokens_.push_back(token);
    ++stats_.passes;
    stats_.drafted_tokens += static_cast<std::int64_t>(drafts_.size());
    row = 0;
  }
}

}  // namespace rml::llm

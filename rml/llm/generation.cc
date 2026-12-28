#include "rml/llm/generation.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/draft.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/prompt_cache.h"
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
      logits_size_(static_cast<std::size_t>(model.config().vocab_size)) {
  logits_ = std::make_unique_for_overwrite<float[]>(logits_size_);
  tokens_.reserve(static_cast<std::size_t>(cache_.capacity()));
}

bool Session::IsStop(TokenId token) const {
  return std::find(stop_ids_.begin(), stop_ids_.end(), token) != stop_ids_.end();
}

void Session::Reset() {
  cache_.Clear();
  tokens_.clear();
  copy_drafter_.Reset();
  if (model_drafter_) model_drafter_->Reset();
  stats_ = {};
}

Status Session::EnableDrafts(std::int64_t max_draft, DecoderLM* model) {
  if (max_draft <= 0) return InvalidArgumentError("session: max_draft must be positive");
  if (model != nullptr) {
    if (model->config().vocab_size != model_->config().vocab_size) {
      return InvalidArgumentError("session: the draft and target vocabularies differ");
    }
    RML_ASSIGN_OR_RETURN(model_drafter_,
                         ModelDrafter::Create(*model, cache_.capacity(), cache_.dtype()));
  }
  max_draft_ = max_draft;
  logits_size_ = static_cast<std::size_t>((max_draft + 1) * model_->config().vocab_size);
  logits_ = std::make_unique_for_overwrite<float[]>(logits_size_);
  draft_.reserve(static_cast<std::size_t>(max_draft));
  hint_.reserve(static_cast<std::size_t>(max_draft));
  pass_.reserve(static_cast<std::size_t>(max_draft + 1));
  return OkStatus();
}

Status Session::Guess(TokenId token, std::int64_t room) {
  // A pass takes 16 tokens for nearly the price of two, and another 16 for a
  // third more. So drafts fill one such group, and more only when the copy
  // has been right for as long.
  constexpr std::int64_t kGroup = 16;
  constexpr std::int64_t kSureStreak = 8;
  // A copy that departs from its source is taken to go on after one changed
  // token. If that was all wrong, it has to show itself right again first.
  if (copied_) misses_ = draft_accepted_ == 0 ? misses_ + 1 : 0;
  copied_ = false;
  draft_.clear();
  room = std::min(room, max_draft_);
  if (room <= 0) return OkStatus();
  tokens_.push_back(token);
  copy_drafter_.Draft(tokens_, room, draft_);
  const std::int64_t streak = copy_drafter_.streak();
  Status status = OkStatus();
  const bool likely = streak >= std::min(4 * misses_, kSureStreak);
  if (model_drafter_ && !(likely && copy_drafter_.sure_of_source())) {
    std::swap(hint_, draft_);
    status =
        model_drafter_->Draft(tokens_, hint_, std::min(room, kGroup - 1), token_seconds_, draft_);
  } else {
    if (!likely) draft_.clear();
    const std::int64_t groups = streak < kGroup ? 1 : streak < 3 * kGroup ? 2 : 4;
    if (static_cast<std::int64_t>(draft_.size()) >= groups * kGroup) {
      draft_.resize(static_cast<std::size_t>(groups * kGroup - 1));
    }
    copied_ = !draft_.empty();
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
  const auto prefill_start = std::chrono::steady_clock::now();
  if (prompt_cache_) {
    const std::int64_t loaded =
        prompt_cache_->Load(prompt.first(prompt.size() - 1), static_cast<std::int64_t>(reused),
                            cache_, model_->thread_pool());
    if (loaded > 0) reused = static_cast<std::size_t>(loaded);
  }
  tokens_.assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(reused));

  stats_ = {};
  stats_.reused_tokens = static_cast<std::int64_t>(reused);
  stats_.prompt_tokens = static_cast<std::int64_t>(prompt.size() - reused);
  const auto vocab = static_cast<std::size_t>(model_->config().vocab_size);
  const std::span<float> logits(logits_.get(), logits_size_);
  RML_RETURN_IF_ERROR(model_->Forward(prompt.subspan(reused), cache_, logits.first(vocab)));
  tokens_.insert(tokens_.end(), prompt.begin() + static_cast<std::ptrdiff_t>(reused), prompt.end());
  stats_.prefill_seconds = SecondsSince(prefill_start);

  const auto decode_start = std::chrono::steady_clock::now();
  const auto finish = [&](StopReason reason) {
    // Tokens drafted beyond the end were run but are not part of the reply.
    cache_.Truncate(static_cast<std::int64_t>(tokens_.size()));
    stats_.decode_seconds = SecondsSince(decode_start);
    // Shorter prompts are read again faster than they are worth storing. A
    // cache that cannot be written only costs time later.
    constexpr std::int64_t kMinStoredTokens = 64;
    if (prompt_cache_ && stats_.prompt_tokens >= kMinStoredTokens) {
      static_cast<void>(prompt_cache_->Save(tokens_, cache_));
    }
    return reason;
  };
  draft_.clear();
  copied_ = false;
  misses_ = 0;
  std::size_t row = 0;  // Of the logits that follow tokens_.
  auto pass_start = decode_start;
  for (;;) {
    const TokenId token = sampler_.Sample(logits.subspan(row * vocab, vocab), tokens_);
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
    if (row < draft_.size() && draft_[row] == token) {
      ++stats_.accepted_tokens;
      ++row;
      tokens_.push_back(token);
      continue;
    }
    cache_.Truncate(static_cast<std::int64_t>(tokens_.size()));
    if (cache_.size() == cache_.capacity()) {
      return finish(StopReason::kContextFull);
    }
    if (stats_.rounds > 0) {
      const double seconds = SecondsSince(pass_start) / static_cast<double>(row + 1);
      token_seconds_ = 0.7 * token_seconds_ + 0.3 * seconds;
    }
    pass_start = std::chrono::steady_clock::now();
    draft_accepted_ = row;
    RML_RETURN_IF_ERROR(Guess(token, std::min(max_new_tokens - stats_.generated_tokens - 1,
                                              cache_.capacity() - cache_.size() - 1)));
    stats_.draft_seconds += SecondsSince(pass_start);
    pass_.assign(1, token);
    pass_.insert(pass_.end(), draft_.begin(), draft_.end());
    RML_RETURN_IF_ERROR(model_->Forward(pass_, cache_, logits.first(pass_.size() * vocab),
                                        /*all_logits=*/true));
    ++stats_.rounds;
    stats_.drafted_tokens += static_cast<std::int64_t>(draft_.size());
    tokens_.push_back(token);
    row = 0;
  }
}

}  // namespace rml::llm

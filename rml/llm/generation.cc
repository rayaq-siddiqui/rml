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
  chances_.reserve(static_cast<std::size_t>(max_draft));
  pass_.reserve(static_cast<std::size_t>(max_draft + 1));
  return OkStatus();
}

Status Session::Guess(TokenId token, std::int64_t room) {
  // One group of tiles with the token itself.
  constexpr std::int64_t kLongestModelDraft = 15;
  // A copy that departs from its source is taken to go on after one changed
  // token. If that was all wrong, it has to show itself right again first.
  if (copied_) {
    misses_ = draft_accepted_ == 0 ? misses_ + 1 : 0;
  } else if (model_drafter_) {
    model_drafter_->Learn(chances_, static_cast<std::int64_t>(draft_accepted_));
  }
  copied_ = false;
  asked_model_ = false;
  draft_.clear();
  chances_.clear();
  room = std::min(room, max_draft_);
  if (room <= 0) return OkStatus();
  tokens_.push_back(token);
  copy_drafter_.Draft(tokens_, room, draft_);
  // Laplace's rule: after a streak of tokens copied right, the next is too with
  // chance right / (right + wrong). What only happens to repeat starts worse.
  const bool sure = copy_drafter_.sure_of_source();
  double right = static_cast<double>(copy_drafter_.streak() + 1);
  const double wrong = static_cast<double>((sure ? 1 : 4) + 2 * misses_);
  double chance = 1.0;
  for (std::size_t i = 0; i < draft_.size(); ++i, right += 1.0) {
    chance *= right / (right + wrong);
    chances_.push_back(chance);
  }
  std::int64_t count = planner_.Choose(chances_);
  copied_ = count > 0;
  if (model_drafter_ && !(copied_ && sure)) {
    if (model_pause_ > 0) {
      --model_pause_;
    } else {
      asked_model_ = true;
      copied_ = false;
      std::swap(hint_, draft_);
      const Status status =
          model_drafter_->Draft(tokens_, hint_, std::min(room, kLongestModelDraft),
                                planner_.PassSeconds(1), draft_, chances_);
      if (!status.ok()) return status;
      count = planner_.Choose(chances_);
    }
  }
  tokens_.pop_back();
  draft_.resize(static_cast<std::size_t>(count));
  chances_.resize(static_cast<std::size_t>(count));
  return OkStatus();
}

void Session::RecordRound(std::int64_t tokens, double seconds) {
  if (!asked_model_) return;
  // Where the draft model costs more time than it saves, as on hard text or
  // with slow passes, it is left alone for a while.
  constexpr double kKeep = 0.8;
  constexpr double kMostLost = 1.5;  // In passes over one token.
  constexpr std::int64_t kPause = 24;
  const double single = planner_.PassSeconds(1);
  model_saved_ = kKeep * model_saved_ + static_cast<double>(tokens) * single - seconds;
  if (model_saved_ < -kMostLost * single) {
    model_saved_ = 0.0;
    model_pause_ = kPause;
  }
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
  chances_.clear();
  copied_ = false;
  asked_model_ = false;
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
      RecordRound(static_cast<std::int64_t>(row + 1), SecondsSince(pass_start));
    }
    pass_start = std::chrono::steady_clock::now();
    draft_accepted_ = row;
    RML_RETURN_IF_ERROR(Guess(token, std::min(max_new_tokens - stats_.generated_tokens - 1,
                                              cache_.capacity() - cache_.size() - 1)));
    stats_.draft_seconds += SecondsSince(pass_start);
    pass_.assign(1, token);
    pass_.insert(pass_.end(), draft_.begin(), draft_.end());
    const auto forward_start = std::chrono::steady_clock::now();
    RML_RETURN_IF_ERROR(model_->Forward(pass_, cache_, logits.first(pass_.size() * vocab),
                                        /*all_logits=*/true));
    planner_.RecordPass(static_cast<std::int64_t>(pass_.size()), SecondsSince(forward_start));
    ++stats_.rounds;
    stats_.drafted_tokens += static_cast<std::int64_t>(draft_.size());
    tokens_.push_back(token);
    row = 0;
  }
}

}  // namespace rml::llm

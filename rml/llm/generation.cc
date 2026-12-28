#include "rml/llm/generation.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/fast_exp.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/drafter.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/prefix_store.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

double SecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// The arg max of `logits` and its softmax probability.
TokenId MostLikely(std::span<const float> logits, float& probability) {
  const auto best = std::max_element(logits.begin(), logits.end());
  const float max = *best;
  float sum = 0.0f;
  for (const float logit : logits) sum += ExpApprox(logit - max);
  probability = 1.0f / sum;
  return static_cast<TokenId>(best - logits.begin());
}

// A chance a draft model's next guess is worth its own cost if it holds as
// often as they usually do.
constexpr double kTypicalDraftChance = 0.8;
constexpr double kNewestRate = 0.2;

// Unlike a lookup, a draft model's guesses cost time even when they are thrown
// away, so one unlucky chain must not cost many passes.
constexpr std::int64_t kMaxModelDraft = 10;

}  // namespace

Expected<Session> Session::Create(DecoderLM& model, const SamplerConfig& sampler,
                                  std::int64_t context_size, std::vector<TokenId> stop_ids,
                                  DType kv_dtype, SpeculationConfig speculation) {
  if (speculation.max_draft < 0) {
    return InvalidArgumentError("session: max_draft must not be negative");
  }
  RML_ASSIGN_OR_RETURN(Sampler s, Sampler::Create(sampler, model.config().vocab_size));
  RML_ASSIGN_OR_RETURN(KvCache cache, model.NewCache(context_size, kv_dtype));
  return Session(model, std::move(s), std::move(cache), std::move(stop_ids),
                 std::move(speculation));
}

Session::Session(DecoderLM& model, Sampler sampler, KvCache cache, std::vector<TokenId> stop_ids,
                 SpeculationConfig speculation)
    : model_(&model),
      sampler_(std::move(sampler)),
      cache_(std::move(cache)),
      stop_ids_(std::move(stop_ids)),
      logits_size_(
          static_cast<std::size_t>((speculation.max_draft + 1) * model.config().vocab_size)),
      logits_(std::make_unique_for_overwrite<float[]>(logits_size_)),
      speculation_(std::move(speculation)) {
  const auto max_draft = static_cast<std::size_t>(speculation_.max_draft);
  tokens_.reserve(static_cast<std::size_t>(cache_.capacity()) + max_draft + 1);
  guesses_.reserve(max_draft);
  chances_.reserve(max_draft);
  batch_.reserve(max_draft + 1);
}

bool Session::IsStop(TokenId token) const {
  return std::find(stop_ids_.begin(), stop_ids_.end(), token) != stop_ids_.end();
}

void Session::Reset() {
  cache_.Clear();
  if (draft_) draft_->cache.Clear();
  tokens_.clear();
  stats_ = {};
}

Status Session::Restore(std::span<const TokenId> prompt, const PrefixStore& store) {
  const auto start = std::chrono::steady_clock::now();
  const auto shared =
      std::mismatch(tokens_.begin(), tokens_.end(), prompt.begin(), prompt.end()).first -
      tokens_.begin();
  cache_.Truncate(shared);
  tokens_.resize(static_cast<std::size_t>(shared));
  if (draft_) draft_->cache.Truncate(std::min<std::int64_t>(draft_->cache.size(), shared));
  const Expected<std::int64_t> size = store.Load(prompt, cache_, model_->thread_pool());
  tokens_.assign(prompt.begin(), prompt.begin() + cache_.size());
  restore_seconds_ = SecondsSince(start);
  return size.status();
}

void Session::GuessFromText(std::int64_t limit) {
  const LookupMatch match = FindSuffix(tokens_);
  if (match.length == 0) return;
  for (std::int64_t i = 0; i < limit; ++i) {
    // Past the end of the text the guesses repeat themselves.
    const std::size_t at = match.next + static_cast<std::size_t>(i);
    const TokenId token = at < tokens_.size() ? tokens_[at] : guesses_[at - tokens_.size()].token;
    guesses_.push_back({token, match.length + i, 0.0f});
    chances_.push_back(policy_.LookupChance(match.length + i));
  }
}

Expected<bool> Session::DraftReady() {
  if (!draft_) {
    if (!speculation_.draft_model || plain_seconds_ == 0.0) return false;
    DecoderLM* model = std::exchange(speculation_.draft_model, nullptr)();
    if (model == nullptr) return false;
    if (model->config().vocab_size != model_->config().vocab_size) {
      return InvalidArgumentError("session: the draft model has another vocabulary");
    }
    RML_ASSIGN_OR_RETURN(KvCache cache, model->NewCache(cache_.capacity(), cache_.dtype()));
    draft_.emplace(Draft{model, std::move(cache),
                         std::vector<float>(static_cast<std::size_t>(model->config().vocab_size))});
  }
  // Reading what it missed must not cost more than the plain passes so far: a
  // short reply about a long text then never pays for it.
  constexpr double kPromptTokenCost = 0.1;  // Of a one-token pass.
  const auto behind =
      static_cast<double>(static_cast<std::int64_t>(tokens_.size()) - draft_->cache.size());
  const double step = draft_->step_seconds > 0.0
                          ? draft_->step_seconds
                          : policy_.PassSeconds(1) *
                                static_cast<double>(draft_->model->WeightBytes()) /
                                static_cast<double>(model_->WeightBytes());
  return behind <= static_cast<double>(speculation_.max_draft + 1) ||
         step * (1.0 + kPromptTokenCost * behind) <= plain_seconds_;
}

Status Session::GuessFromDraft(std::int64_t limit) {
  Draft& draft = *draft_;
  const std::size_t context = tokens_.size();
  double rate = std::max(draft_rate_, 1.0 / policy_.PassSeconds(1));
  double survives = 1.0;
  Status status = OkStatus();
  for (std::int64_t i = 0; i < std::min(limit, kMaxModelDraft); ++i) {
    // One more guess has to earn its draft step and its place in the pass.
    const double cost =
        draft.step_seconds + policy_.PassSeconds(i + 2) - policy_.PassSeconds(i + 1);
    if (i > 0 && survives * kTypicalDraftChance < rate * cost) break;
    const auto missing =
        std::span<const TokenId>(tokens_).subspan(static_cast<std::size_t>(draft.cache.size()));
    const auto start = std::chrono::steady_clock::now();
    status = draft.model->Forward(missing, draft.cache, draft.logits);
    if (!status.ok()) break;
    float q = 0.0f;
    const TokenId token = MostLikely(draft.logits, q);
    if (missing.size() == 1) {
      const double seconds = SecondsSince(start);
      draft.step_seconds = draft.step_seconds > 0.0
                               ? draft.step_seconds + kNewestRate * (seconds - draft.step_seconds)
                               : seconds;
    }
    guesses_.push_back({token, 0, q});
    chances_.push_back(policy_.DraftChance(q));
    survives *= chances_.back();
    tokens_.push_back(token);
  }
  tokens_.resize(context);
  return status;
}

Status Session::Guess(std::int64_t limit) {
  guesses_.clear();
  chances_.clear();
  if (limit <= 0) return OkStatus();
  GuessFromText(limit);
  std::int64_t count = policy_.BestLength(chances_);
  double expected = 1.0;
  double survives = 1.0;
  for (std::int64_t i = 0; i < count; ++i) {
    survives *= chances_[static_cast<std::size_t>(i)];
    expected += survives;
  }
  if (count == 0 || expected / policy_.PassSeconds(count + 1) < draft_rate_) {
    RML_ASSIGN_OR_RETURN(const bool ready, DraftReady());
    if (ready) {
      guesses_.clear();
      chances_.clear();
      RML_RETURN_IF_ERROR(GuessFromDraft(limit));
      count = policy_.BestLength(chances_);
    }
  }
  guesses_.resize(static_cast<std::size_t>(count));
  return OkStatus();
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
  const auto vocab = static_cast<std::size_t>(model_->config().vocab_size);
  const std::span<float> logits(logits_.get(), logits_size_);
  if (draft_) {
    draft_->cache.Truncate(std::min(draft_->cache.size(), static_cast<std::int64_t>(reused)));
  }
  RML_RETURN_IF_ERROR(model_->Forward(prompt.subspan(reused), cache_, logits.first(vocab)));
  tokens_.insert(tokens_.end(), prompt.begin() + static_cast<std::ptrdiff_t>(reused), prompt.end());
  stats_.prefill_seconds = SecondsSince(prefill_start) + std::exchange(restore_seconds_, 0.0);

  const auto decode_start = std::chrono::steady_clock::now();
  plain_seconds_ = 0.0;
  // Leaves in the caches just the tokens reported before the last one.
  const auto finish = [&](StopReason reason) {
    const auto size = static_cast<std::int64_t>(tokens_.size());
    cache_.Truncate(size);
    if (draft_) draft_->cache.Truncate(std::min(draft_->cache.size(), size));
    stats_.decode_seconds = SecondsSince(decode_start);
    return reason;
  };
  // Reports a sampled token; a reason to stop, if there is one.
  const auto report = [&](TokenId token) -> std::optional<StopReason> {
    if (IsStop(token)) return StopReason::kStopToken;
    ++stats_.generated_tokens;
    if (!on_token(token)) return StopReason::kCallerStopped;
    if (stats_.generated_tokens == max_new_tokens) return StopReason::kMaxTokens;
    if (static_cast<std::int64_t>(tokens_.size()) == cache_.capacity()) {
      return StopReason::kContextFull;
    }
    return std::nullopt;
  };

  TokenId token = sampler_.Sample(logits.first(vocab), tokens_);
  if (const auto reason = report(token)) return finish(*reason);
  for (;;) {
    const auto pass_start = std::chrono::steady_clock::now();
    const std::int64_t room = cache_.capacity() - cache_.size() - 1;
    // `token` counts as part of the text the guesses continue.
    tokens_.push_back(token);
    const Status guessed = Guess(
        std::min({speculation_.max_draft, room, max_new_tokens - stats_.generated_tokens - 1}));
    tokens_.pop_back();
    RML_RETURN_IF_ERROR(guessed);

    batch_.assign(1, token);
    for (const Guessed& guess : guesses_) batch_.push_back(guess.token);
    const auto forward_start = std::chrono::steady_clock::now();
    RML_RETURN_IF_ERROR(model_->Forward(batch_, cache_, logits.first(batch_.size() * vocab),
                                        /*all_logits=*/true));
    policy_.RecordPass(static_cast<std::int64_t>(batch_.size()), SecondsSince(forward_start));
    ++stats_.passes;
    stats_.drafted_tokens += static_cast<std::int64_t>(guesses_.size());

    std::size_t row = 0;
    for (bool held = true; held; ++row) {
      tokens_.push_back(token);
      token = sampler_.Sample(logits.subspan(row * vocab, vocab), tokens_);
      held = row < guesses_.size() && guesses_[row].token == token;
      if (row < guesses_.size()) {
        const Guessed& guess = guesses_[row];
        if (guess.match > 0) {
          policy_.RecordLookup(guess.match, held);
        } else {
          policy_.RecordDraft(guess.q, held);
        }
      }
      stats_.accepted_tokens += held ? 1 : 0;
      if (const auto reason = report(token)) return finish(*reason);
    }
    const auto size = static_cast<std::int64_t>(tokens_.size());
    cache_.Truncate(size);
    if (draft_) draft_->cache.Truncate(std::min(draft_->cache.size(), size));
    const double seconds = SecondsSince(pass_start);
    if (guesses_.empty()) {
      plain_seconds_ += seconds;
    } else if (guesses_[0].match == 0) {
      const double rate = static_cast<double>(row) / seconds;
      draft_rate_ = draft_rate_ > 0.0 ? draft_rate_ + kNewestRate * (rate - draft_rate_) : rate;
    }
  }
}

}  // namespace rml::llm

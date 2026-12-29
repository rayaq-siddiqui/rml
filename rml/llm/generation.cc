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
constexpr double kNewWeight = 0.3;
// How much of the record of a draft model's guesses the next pass keeps.
constexpr double kDecay = 0.9;
// The likely probability of a draft model's next guess, before it is made.
constexpr double kNextChance = 0.7;
// Copying must promise this share of the time of going on without, as the
// promise is an estimate.
constexpr double kWorthwhile = 0.9;

// The most copied tokens a draft model checks at once.
constexpr std::size_t kMaxChecked = 31;

void Average(double& average, double value) {
  average = average == 0.0 ? value : average + kNewWeight * (value - average);
}

// How many copied tokens to check in one pass.
struct Copies {
  std::size_t count = 0;
  double tokens = 1.0;   // What the pass is likely to give, copies and all.
  double seconds = 0.0;  // For each of those.
};

// The number out of `max` for which a pass takes the least time per token, if
// each is right with a chance of `accuracy` once those before it are.
Copies WorthCopying(double accuracy, std::size_t max, const PassTimes& times) {
  Copies best;
  best.seconds = times.Predict(1);
  double chance = 1.0;
  double tokens = 1.0;
  for (std::size_t i = 1; i <= max; ++i) {
    chance *= accuracy;
    tokens += chance;
    const double seconds = times.Predict(1 + i) / tokens;
    if (seconds < best.seconds) best = {i, tokens, seconds};
  }
  return best;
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
  drafts_.reserve(kMaxDrafts);
  copies_.reserve(kMaxDrafts);
  checked_.reserve(kMaxChecked);
  guesses_.reserve(kMaxChecked + 1);
  probabilities_.reserve(kMaxDrafts);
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

void Session::AddLookup(std::size_t max) {
  lookup_.Draft(tokens_, max, copies_);
  const Copies worth = WorthCopying(lookup_.accuracy(), copies_.size(), pass_times_);
  copies_unused_ = !copies_.empty();
  if (worth.count == 0 || worth.seconds >= kWorthwhile * pass_times_.Predict(1)) return;
  if (draft_model_ && worth.seconds > drafted_reply_seconds_) return;
  drafts_.assign(copies_.begin(), copies_.begin() + static_cast<std::ptrdiff_t>(worth.count));
  copies_unused_ = false;
}

Status Session::Draft(TokenId next, std::size_t max) {
  drafts_.clear();
  first_copy_ = 0;
  copies_unused_ = false;
  max = std::min(max, kMaxDrafts);
  if (max == 0) return OkStatus();
  tokens_.push_back(next);
  if (lookup_on_) AddLookup(max);
  Status status;
  if (draft_model_ && drafts_.empty()) {
    const std::size_t size = tokens_.size();
    status = DraftWithModel(max);
    tokens_.resize(size);
  }
  tokens_.pop_back();
  return status;
}

Status Session::DraftWithModel(std::size_t max) {
  const double plain = pass_times_.Predict(1);
  // A pass of either model is worth its time if what it is likely to save is
  // more.
  const double typical =
      drafted_reply_seconds_ > 0.0 ? std::min(plain, drafted_reply_seconds_) : plain;
  const auto worth = [typical](double seconds) { return std::clamp(seconds / typical, 0.05, 0.9); };
  const double agreement = draft_right_ / draft_expected_;
  probabilities_.clear();
  probe_ = lookup_;
  double chance = 1.0;  // That all guesses so far are right.
  double expected = 0.0;
  std::size_t alone = 0;  // Guesses that were not copies.
  while (drafts_.size() < max && alone < max_model_drafts_) {
    // Text that looks like a copy is checked by the draft model many tokens at
    // a time.
    Copies copies;
    if (lookup_on_) {
      probe_.Draft(tokens_, std::min(max - drafts_.size() - 1, kMaxChecked), checked_);
      copies = WorthCopying(probe_.accuracy(), checked_.size(), draft_model_->pass_times());
    }
    checked_.resize(copies.count);
    if (!drafts_.empty() && kNextChance * chance * copies.tokens <
                                worth(draft_model_->pass_times().Predict(1 + copies.count))) {
      break;
    }
    RML_RETURN_IF_ERROR(draft_model_->Check(tokens_, checked_, guesses_));

    std::size_t agreed = 0;
    bool likely = true;
    for (const ModelDrafter::Guess& guess : guesses_) {
      const double extra =
          pass_times_.Predict(drafts_.size() + 2) - pass_times_.Predict(drafts_.size() + 1);
      const double right = chance * guess.probability * agreement;
      likely = right >= worth(extra);
      if (!likely) break;
      chance = right;
      expected += chance;
      probabilities_.push_back(guess.probability);
      drafts_.push_back(guess.token);
      tokens_.push_back(guess.token);
      if (IsStop(guess.token)) {
        likely = false;
        break;
      }
      if (agreed == checked_.size() || checked_[agreed] != guess.token) {
        ++alone;
        break;
      }
      ++agreed;
    }
    if (!likely) break;
    probe_.Observe(checked_.size(), agreed, tokens_.back());
  }
  first_copy_ = drafts_.size();
  if (pass_times_.Predict(1 + drafts_.size()) / (1.0 + expected) > plain) {
    drafts_.clear();
    first_copy_ = 0;
  }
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
  first_copy_ = 0;
  copies_unused_ = false;
  bool model_guessed = false;
  double pass_seconds = 0.0;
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
    if (row >= first_copy_ && first_copy_ < drafts_.size()) {
      lookup_.Observe(drafts_.size() - first_copy_, row - first_copy_, token);
    } else if (copies_unused_) {
      lookup_.Observe(1, copies_[0] == token ? 1 : 0, token);
    }
    if (model_guessed) {
      Average(drafted_reply_seconds_, pass_seconds / static_cast<double>(row + 1));
      draft_right_ =
          kDecay * draft_right_ + static_cast<double>(std::min(row, probabilities_.size()));
      draft_expected_ *= kDecay;
      for (std::size_t i = 0; i < std::min(row + 1, probabilities_.size()); ++i) {
        draft_expected_ += probabilities_[i];
      }
    }
    const auto pass_start = std::chrono::steady_clock::now();
    const std::int64_t room = std::min(cache_.capacity() - cache_.size() - 1,
                                       max_new_tokens - stats_.generated_tokens - 1);
    RML_RETURN_IF_ERROR(Draft(token, static_cast<std::size_t>(room)));
    const std::size_t rows = drafts_.size() + 1;
    if (logits_.size() < rows * vocab) logits_.resize(rows * vocab);
    TokenId batch[kMaxDrafts + 1];
    batch[0] = token;
    std::copy(drafts_.begin(), drafts_.end(), batch + 1);
    const auto forward_start = std::chrono::steady_clock::now();
    RML_RETURN_IF_ERROR(model_->Forward({batch, rows}, cache_,
                                        std::span(logits_).first(rows * vocab),
                                        /*all_logits=*/true));
    pass_times_.Observe(rows, SecondsSince(forward_start));
    pass_seconds = SecondsSince(pass_start);
    model_guessed = first_copy_ > 0;
    tokens_.push_back(token);
    ++stats_.passes;
    stats_.drafted_tokens += static_cast<std::int64_t>(drafts_.size());
    row = 0;
  }
}

}  // namespace rml::llm

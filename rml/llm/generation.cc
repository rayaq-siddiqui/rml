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
// How accurate copying must have been to take over from a draft model.
constexpr double kSureCopy = 0.6;
// Copying must promise this share of the time of going on without, as the
// promise is an estimate.
constexpr double kWorthwhile = 0.9;

void Average(double& average, double value) {
  average = average == 0.0 ? value : average + kNewWeight * (value - average);
}

}  // namespace

std::size_t PassTimes::SizeIndex(std::size_t tokens) {
  std::size_t i = 0;
  for (std::size_t size : {1, 4, 8, 16, 32}) {
    if (tokens <= size) return i;
    ++i;
  }
  return i;
}

// A size not seen yet is assumed to relate to the nearest one seen as on a CPU
// with AMX; trying it once tells.
double PassTimes::Predict(std::size_t tokens) const {
  constexpr double kRelative[kSizes] = {1.0, 1.7, 1.8, 1.9, 2.7, 4.8};
  const std::size_t i = SizeIndex(tokens);
  for (std::size_t distance = 0; distance < kSizes; ++distance) {
    for (const std::size_t j : {i - distance, i + distance}) {  // Wraps to a large j.
      if (j < kSizes && seconds_[j] > 0.0) return seconds_[j] * kRelative[i] / kRelative[j];
    }
  }
  return kRelative[i];
}

void PassTimes::Observe(std::size_t tokens, double seconds) {
  Average(seconds_[SizeIndex(tokens)], seconds);
}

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

double Session::AddLookup(std::size_t max, double expected, double chance, double best) {
  lookup_.Draft(tokens_, max, copies_);
  const double accuracy = lookup_.accuracy();
  std::size_t length = 0;
  double tokens = 1.0 + expected;  // Reply tokens a pass is likely to give.
  for (std::size_t i = 1; i <= copies_.size(); ++i) {
    chance *= accuracy;
    tokens += chance;
    const double seconds = pass_times_.Predict(1 + drafts_.size() + i) / tokens;
    if (seconds < best) {
      best = seconds;
      length = i;
    }
  }
  first_copy_ = drafts_.size();
  drafts_.insert(drafts_.end(), copies_.begin(),
                 copies_.begin() + static_cast<std::ptrdiff_t>(length));
  return best;
}

Status Session::Draft(TokenId next, std::size_t max) {
  drafts_.clear();
  first_copy_ = 0;
  copies_unused_ = false;
  max = std::min(max, kMaxDrafts);
  if (max == 0) return OkStatus();
  tokens_.push_back(next);
  double best = pass_times_.Predict(1);  // Seconds per reply token.
  if (lookup_on_) {
    best = AddLookup(max, 0.0, 1.0, kWorthwhile * best);
    copies_unused_ = drafts_.empty() && !copies_.empty();
  }
  Status status;
  if (draft_model_ && (drafts_.empty() || best > drafted_reply_seconds_)) {
    const std::size_t size = tokens_.size();
    status = DraftWithModel(max);
    tokens_.resize(size);
  }
  tokens_.pop_back();
  return status;
}

Status Session::DraftWithModel(std::size_t max) {
  drafts_.clear();
  const double plain = pass_times_.Predict(1);
  // Another guess is worth its time if what it is likely to save is more.
  const double typical =
      drafted_reply_seconds_ > 0.0 ? std::min(plain, drafted_reply_seconds_) : plain;
  double chance = 1.0;  // That all guesses so far are right.
  double expected = 0.0;
  while (drafts_.size() < std::min(max, max_model_drafts_)) {
    const auto start = std::chrono::steady_clock::now();
    RML_ASSIGN_OR_RETURN(const ModelDrafter::Guess guess, draft_model_->Next(tokens_));
    // The first guess also reads what the last pass added.
    if (!drafts_.empty() || draft_seconds_ == 0.0) Average(draft_seconds_, SecondsSince(start));
    chance *= guess.probability;
    if (chance < std::clamp(draft_seconds_ / typical, 0.1, 0.9)) break;
    expected += chance;
    drafts_.push_back(guess.token);
    tokens_.push_back(guess.token);
    // Guesses that have run into a repetition need no model to go on.
    if (lookup_on_ && drafts_.size() < max) {
      const std::size_t guessed = drafts_.size();
      copies_unused_ = false;
      AddLookup(max - guessed, expected, chance,
                pass_times_.Predict(1 + guessed) / (1.0 + expected));
      if (drafts_.size() > guessed && lookup_.accuracy() >= kSureCopy) return OkStatus();
      drafts_.resize(guessed);
    }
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

#include "rml/llm/drafter.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/fast_exp.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

// With their pending token, drafts of these lengths fill whole tiles of 16
// inputs (rml/quant/dot.h).
constexpr std::size_t kMinLookup = 15;
constexpr std::size_t kMaxLookup = 63;
constexpr std::size_t kMaxSubstitutions = 64;
// Older outcomes count for less, so that a change of subject shows.
constexpr double kDecay = 0.9;

// The most likely token and its probability.
std::pair<TokenId, double> Best(std::vector<float>& logits) {
  const auto best = std::max_element(logits.begin(), logits.end());
  const auto token = static_cast<TokenId>(best - logits.begin());
  const float max = *best;
  for (float& x : logits) x -= max;
  ExpInPlace(logits);
  constexpr std::size_t kSums = 16;
  float sums[kSums] = {};
  std::size_t i = 0;
  for (; i + kSums <= logits.size(); i += kSums) {
    for (std::size_t j = 0; j < kSums; ++j) sums[j] += logits[i + j];
  }
  double total = 0.0;
  for (const float sum : sums) total += sum;
  for (; i < logits.size(); ++i) total += logits[i];
  return {token, 1.0 / total};
}

}  // namespace

TokenId LookupDrafter::Substitute(TokenId token) const {
  for (const auto& [from, to] : substitutions_) {
    if (from == token) return to;
  }
  return token;
}

void LookupDrafter::Draft(std::span<const TokenId> context, std::size_t max,
                          std::vector<TokenId>& out) {
  out.clear();
  copied_.clear();
  drafted_ = 0;
  if (context.size() < 2 || max == 0) return;

  // The longest match with the end of the context; of equals, the first after
  // the place last copied from, else the latest.
  const std::size_t size = context.size();
  const TokenId last = context[size - 1];
  std::size_t best = 0;
  std::size_t source = 0;
  bool ahead = false;
  for (std::size_t at = 1; at < size; ++at) {
    if (context[at - 1] != last) continue;
    std::size_t match = 1;
    while (match < kMaxMatch && match < at &&
           context[at - 1 - match] == context[size - 1 - match]) {
      ++match;
    }
    const bool is_ahead = resume_ != 0 && at >= resume_;
    if (match > best || (match == best && !ahead)) {
      best = match;
      source = at;
      ahead = is_ahead;
    }
  }
  if (best < 2 && resume_ != 0 && resume_ < size) {
    best = 0;
    source = resume_;
  } else if (best == 0) {
    return;
  }
  match_ = best;
  source_ = source;
  // A source that reaches the end of the context goes on into the draft.
  for (std::size_t i = 0; i < max; ++i) {
    const std::size_t at = source + i;
    const TokenId token = at < size ? context[at] : out[at - size];
    copied_.push_back(token);
    out.push_back(at < size ? Substitute(token) : token);
  }
  drafted_ = out.size();
}

double LookupDrafter::confidence() const {
  return drafted_ == 0 ? 0.0 : outcomes_[match_].right / outcomes_[match_].total;
}

void LookupDrafter::Observe(std::size_t accepted, TokenId actual) {
  if (drafted_ == 0) return;
  Outcomes& outcome = outcomes_[match_];
  outcome.right = outcome.right * kDecay + (accepted > 0 ? 1.0 : 0.0);
  outcome.total = outcome.total * kDecay + 1.0;
  if (accepted >= drafted_) {
    length_ = std::min(kMaxLookup, 2 * length_ + 1);
    resume_ = source_ + drafted_;
    drafted_ = 0;
    return;
  }
  length_ = accepted >= kMinLookup ? length_ : kMinLookup;
  // Two misses in a row are not an edit but another text.
  resume_ = match_ == 0 && accepted == 0 ? 0 : source_ + accepted + 1;
  if (resume_ != 0) {
    const TokenId from = copied_[accepted];
    std::erase_if(substitutions_, [from](const auto& pair) { return pair.first == from; });
    if (from != actual) {
      if (substitutions_.size() == kMaxSubstitutions) substitutions_.pop_back();
      substitutions_.insert(substitutions_.begin(), {from, actual});
    }
  }
  drafted_ = 0;
}

Expected<ModelDrafter> ModelDrafter::Create(DecoderLM& model, std::int64_t vocab_size,
                                            std::int64_t context_size, DType kv_dtype) {
  if (model.config().vocab_size != vocab_size) {
    return InvalidArgumentError("drafter: the draft and target vocabularies differ");
  }
  RML_ASSIGN_OR_RETURN(KvCache cache, model.NewCache(context_size, kv_dtype));
  return ModelDrafter(model, std::move(cache));
}

ModelDrafter::ModelDrafter(DecoderLM& model, KvCache cache)
    : model_(&model),
      cache_(std::move(cache)),
      logits_(static_cast<std::size_t>(model.config().vocab_size)) {
  cached_.reserve(static_cast<std::size_t>(cache_.capacity()));
}

void ModelDrafter::Reset() {
  cache_.Clear();
  cached_.clear();
}

Status ModelDrafter::Draft(std::span<const TokenId> context, std::size_t max, double min_chance,
                           std::vector<TokenId>& out) {
  out.clear();
  const auto capacity = static_cast<std::size_t>(cache_.capacity());
  if (context.empty() || context.size() > capacity) return OkStatus();
  max = std::min(max, capacity - context.size() + 1);
  if (max == 0) return OkStatus();
  // Keep what the context shares with the last one, but run its last token.
  const auto shared = static_cast<std::size_t>(
      std::mismatch(cached_.begin(), cached_.end(), context.begin(), context.end()).first -
      cached_.begin());
  const std::size_t kept = std::min(shared, context.size() - 1);
  cache_.Truncate(static_cast<std::int64_t>(kept));
  cached_.resize(kept);
  std::span<const TokenId> input = context.subspan(kept);
  double chance = 1.0;
  while (true) {
    RML_RETURN_IF_ERROR(model_->Forward(input, cache_, logits_));
    cached_.insert(cached_.end(), input.begin(), input.end());
    const auto [token, probability] = Best(logits_);
    chance *= probability;
    if (chance < min_chance) return OkStatus();
    out.push_back(token);
    if (out.size() == max) return OkStatus();
    input = std::span<const TokenId>(&out.back(), 1);
  }
}

}  // namespace rml::llm

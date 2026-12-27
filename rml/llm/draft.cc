#include "rml/llm/draft.h"

#include <algorithm>
#include <chrono>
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

// Shortest repeat worth following; two tokens match by chance too often.
constexpr std::int64_t kMinMatch = 3;
constexpr std::int64_t kLongestMatch = 32;
// A run this long is a copy whose departures are edits, not a coincidence.
constexpr std::int64_t kTrustedRun = 5;
// How far apart in the source two sides of an edit may be, and how many reply
// tokens may pass before giving up on finding the other side.
constexpr std::int64_t kRealignWindow = 24;
constexpr std::int64_t kLongestReplacement = 8;
// Copied tokens that confirm a replacement.
constexpr std::int64_t kConfirm = 2;
constexpr std::size_t kMaxReplacements = 16;

std::size_t Size(std::int64_t n) { return static_cast<std::size_t>(n); }

}  // namespace

void CopyDrafter::Reset() { *this = CopyDrafter(); }

void CopyDrafter::Observe(std::span<const TokenId> context, std::int64_t position) {
  if (source_ < 0) return;
  if (context[Size(source_)] == context[Size(position)]) {
    ++source_;
    ++run_;
    if (departed_ && ++matched_since_ >= kConfirm) Remember(context);
    return;
  }
  Realign(context, position);
}

void CopyDrafter::Realign(std::span<const TokenId> context, std::int64_t position) {
  if (!departed_) {
    if (run_ < kTrustedRun) {
      source_ = -1;
      run_ = 0;
      return;
    }
    departed_ = true;
    departed_source_ = source_;
    departed_reply_ = position;
  }
  if (position - departed_reply_ >= kLongestReplacement) {
    departed_ = false;
    source_ = -1;
    run_ = 0;
    return;
  }
  // The reply's token may be the source's a little further on; if not, take
  // the replacement to be as long as what it replaces.
  const TokenId token = context[Size(position)];
  const std::int64_t end = std::min(departed_source_ + kRealignWindow, position);
  std::int64_t q = departed_source_ + 1;
  while (q < end && context[Size(q)] != token) ++q;
  if (q < end) {
    rejoined_source_ = q;
    rejoined_reply_ = position;
    source_ = q + 1;
    matched_since_ = 1;
  } else {
    source_ = std::min(departed_source_ + position - departed_reply_ + 1, position);
    rejoined_source_ = source_;
    rejoined_reply_ = position + 1;
    matched_since_ = 0;
  }
}

void CopyDrafter::Remember(std::span<const TokenId> context) {
  departed_ = false;
  const auto slice = [&](std::int64_t begin, std::int64_t end) {
    return std::vector<TokenId>(context.begin() + begin, context.begin() + end);
  };
  Replacement r{slice(departed_source_, rejoined_source_), slice(departed_reply_, rejoined_reply_),
                context[Size(rejoined_source_)]};
  if (static_cast<std::int64_t>(r.from.size()) > kLongestReplacement) return;
  std::erase_if(replacements_,
                [&](const Replacement& old) { return old.from == r.from && old.next == r.next; });
  if (replacements_.size() == kMaxReplacements) replacements_.erase(replacements_.begin());
  replacements_.push_back(std::move(r));
}

void CopyDrafter::FindSource(std::span<const TokenId> context) {
  const auto size = static_cast<std::int64_t>(context.size());
  std::int64_t best = kMinMatch - 1;
  for (std::int64_t end = size - 1; end >= kMinMatch; --end) {
    std::int64_t match = 0;
    while (match < kLongestMatch && match < end &&
           context[Size(end - 1 - match)] == context[Size(size - 1 - match)]) {
      ++match;
    }
    if (match > best) {
      best = match;
      source_ = end;
      run_ = match;
      if (match == kLongestMatch) return;
    }
  }
}

void CopyDrafter::Draft(std::span<const TokenId> context, std::int64_t max,
                        std::vector<TokenId>& out) {
  out.clear();
  const auto size = static_cast<std::int64_t>(context.size());
  if (size < seen_) Reset();
  for (; seen_ < size; ++seen_) Observe(context, seen_);
  if (source_ < 0) FindSource(context);
  if (source_ < 0) return;
  // Copying may run on into the draft itself, as in a repeating line.
  const auto at = [&](std::int64_t i) { return i < size ? context[Size(i)] : out[Size(i - size)]; };
  const auto room = [&] { return static_cast<std::int64_t>(out.size()) < max; };
  std::int64_t p = source_;
  while (room() && p < size + static_cast<std::int64_t>(out.size())) {
    const Replacement* replacement = nullptr;
    for (const Replacement& r : replacements_) {
      const auto length = static_cast<std::int64_t>(r.from.size());
      if (p + length >= size || context[Size(p + length)] != r.next) continue;
      if (std::equal(r.from.begin(), r.from.end(), context.begin() + p)) replacement = &r;
    }
    // Do not insert twice what the reply has just inserted.
    if (replacement == nullptr || (out.empty() && replacement->from.empty())) {
      out.push_back(at(p++));
      continue;
    }
    for (const TokenId token : replacement->to) {
      if (room()) out.push_back(token);
    }
    p += static_cast<std::int64_t>(replacement->from.size());
    if (replacement->from.empty() && room()) out.push_back(at(p++));
  }
}

Expected<ModelDrafter> ModelDrafter::Create(DecoderLM& model, std::int64_t context_size,
                                            DType kv_dtype) {
  RML_ASSIGN_OR_RETURN(KvCache cache, model.NewCache(context_size, kv_dtype));
  return ModelDrafter(model, std::move(cache));
}

ModelDrafter::ModelDrafter(DecoderLM& model, KvCache cache)
    : model_(&model),
      cache_(std::move(cache)),
      logits_(Size(model.output_size())),
      scratch_(logits_.size()) {
  cached_.reserve(Size(cache_.capacity()));
}

void ModelDrafter::Reset() {
  cache_.Clear();
  cached_.clear();
}

Status ModelDrafter::Draft(std::span<const TokenId> context, std::int64_t max, double token_seconds,
                           std::vector<TokenId>& out) {
  out.clear();
  max = std::min(max, cache_.capacity() - static_cast<std::int64_t>(context.size()));
  if (max <= 0) return OkStatus();
  const auto shared = std::min<std::ptrdiff_t>(
      std::mismatch(cached_.begin(), cached_.end(), context.begin(), context.end()).first -
          cached_.begin(),
      static_cast<std::ptrdiff_t>(context.size()) - 1);
  cache_.Truncate(shared);
  cached_.assign(context.begin(), context.end());
  std::span<const TokenId> input = context.subspan(static_cast<std::size_t>(shared));
  double chance = 1.0;
  for (;;) {
    const auto start = std::chrono::steady_clock::now();
    RML_RETURN_IF_ERROR(model_->Forward(input, cache_, logits_));
    const auto best = std::max_element(logits_.begin(), logits_.end());
    for (std::size_t i = 0; i < logits_.size(); ++i) scratch_[i] = logits_[i] - *best;
    ExpInPlace(scratch_);
    double sum = 0.0;
    for (const float p : scratch_) sum += p;
    chance /= sum;
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (input.size() == 1) {
      step_seconds_ = step_seconds_ == 0.0 ? seconds : 0.8 * step_seconds_ + 0.2 * seconds;
    }
    if (chance * token_seconds < step_seconds_) return OkStatus();
    out.push_back(model_->OutputToken(best - logits_.begin()));
    if (static_cast<std::int64_t>(out.size()) >= max) return OkStatus();
    cached_.push_back(out.back());
    input = std::span<const TokenId>(&cached_.back(), 1);
  }
}

}  // namespace rml::llm

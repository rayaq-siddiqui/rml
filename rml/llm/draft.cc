#include "rml/llm/draft.h"

#include <algorithm>
#include <array>
#include <bit>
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
// How far apart in the source two sides of an edit may be, and how many reply
// tokens may pass before giving up on finding the other side.
constexpr std::int64_t kRealignWindow = 24;
constexpr std::int64_t kLongestReplacement = 8;
// Copied tokens that confirm a replacement.
constexpr std::int64_t kConfirm = 2;
constexpr std::size_t kMaxReplacements = 16;

// ModelDrafter: a context it has not seen is read from here on only, which is
// enough for guesses and does not delay the first of them.
constexpr std::int64_t kFirstWindow = 256;
// A pass over one token before any was timed. Only the drafter's own first step
// is compared with it.
constexpr double kUnmeasuredSeconds = 0.05;

// 0 for 1, 1 for 2, 2 for 3-4, 3 for 5-8 and so on.
std::size_t SizeClass(std::int64_t tokens) {
  return static_cast<std::size_t>(std::bit_width(static_cast<std::uint64_t>(tokens - 1)));
}

// Tokens of a hint read in one pass, with the one before them.
constexpr std::int64_t kMaxRows = 16;

std::size_t Size(std::int64_t n) { return static_cast<std::size_t>(n); }

}  // namespace

void CopyDrafter::Reset() { *this = CopyDrafter(); }

void CopyDrafter::Observe(std::span<const TokenId> context, std::int64_t position) {
  if (source_ < 0) return;
  if (context[Size(source_)] == context[Size(position)]) {
    ++source_;
    ++run_;
    ++streak_;
    if (departed_ && ++matched_since_ >= kConfirm) Remember(context);
    return;
  }
  streak_ = 0;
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
      streak_ = match;
      if (match == kLongestMatch) return;
    }
  }
}

void CopyDrafter::Draft(std::span<const TokenId> context, std::int64_t max,
                        std::vector<TokenId>& out) {
  out.clear();
  const auto size = static_cast<std::int64_t>(context.size());
  if (size < seen_) Reset();
  const bool followed = seen_ > 0;
  for (; seen_ < size; ++seen_) {
    // A pass may have started to copy and departed again in one go.
    if (followed && source_ < 0) FindSource(context.first(Size(seen_)));
    Observe(context, seen_);
  }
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
      logits_(Size(kMaxRows * model.output_size())),
      scratch_(Size(model.output_size())) {
  cached_.reserve(Size(cache_.capacity()));
}

void ModelDrafter::Learn(std::span<const double> checked, std::int64_t right) {
  constexpr double kKeep = 0.9;
  constexpr double kPrior = 3.0;
  const double trust = std::min(1.0, (right_ + kPrior) / (expected_ + kPrior));
  double expected = 0.0;
  for (const double chance : checked) expected += chance / trust;
  right_ = kKeep * right_ + static_cast<double>(right);
  expected_ = kKeep * expected_ + expected;
}

void ModelDrafter::Reset() {
  cache_.Clear();
  cached_.clear();
  start_ = 0;
}

Status ModelDrafter::Draft(std::span<const TokenId> context, std::span<const TokenId> hint,
                           std::int64_t max, double token_seconds, std::vector<TokenId>& out,
                           std::vector<double>& chances) {
  out.clear();
  chances.clear();
  if (context.empty()) return InvalidArgumentError("draft: no context");
  const auto length = static_cast<std::int64_t>(context.size());
  if (length - start_ < 1) Reset();
  auto shared = std::min<std::ptrdiff_t>(
      std::ranges::mismatch(cached_, context.subspan(static_cast<std::size_t>(start_))).in1 -
          cached_.begin(),
      length - start_ - 1);
  if (shared == 0) start_ = std::max<std::int64_t>(0, length - kFirstWindow);
  max = std::min(max, cache_.capacity() - (length - start_));
  if (max <= 0) return OkStatus();
  cache_.Truncate(shared);
  const std::span<const TokenId> window = context.subspan(static_cast<std::size_t>(start_));
  cached_.assign(window.begin(), window.end());

  const auto row_size = static_cast<std::size_t>(model_->output_size());
  constexpr double kPrior = 3.0;
  const double trust = std::min(1.0, (right_ + kPrior) / (expected_ + kPrior));
  double chance = 1.0;
  // Runs cached_[shared, end) and reads the last `rows` rows of logits.
  for (std::int64_t rows = 1;;) {
    const auto start = std::chrono::steady_clock::now();
    const std::span<const TokenId> input =
        std::span<const TokenId>(cached_).subspan(static_cast<std::size_t>(shared));
    RML_RETURN_IF_ERROR(model_->Forward(
        input, cache_, std::span(logits_).first(static_cast<std::size_t>(rows) * row_size),
        /*all_logits=*/rows > 1));
    const std::int64_t end = cache_.size();
    for (std::int64_t row = 0; row < rows; ++row) {
      const auto logits = std::span<const float>(logits_).subspan(
          static_cast<std::size_t>(row) * row_size, row_size);
      const auto best = std::max_element(logits.begin(), logits.end());
      for (std::size_t i = 0; i < row_size; ++i) scratch_[i] = logits[i] - *best;
      ExpInPlace(scratch_);
      double sum = 0.0;
      for (const float p : scratch_) sum += p;
      chance /= sum;
      if (input.size() == 1) {
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        step_seconds_ = step_seconds_ == 0.0 ? seconds : 0.8 * step_seconds_ + 0.2 * seconds;
      }
      if (trust * chance * token_seconds < step_seconds_) return OkStatus();
      const TokenId token = model_->OutputToken(best - logits.begin());
      out.push_back(token);
      chances.push_back(trust * chance);
      if (static_cast<std::int64_t>(out.size()) >= max) return OkStatus();
      const std::int64_t next = end - rows + row + 1;
      if (next < end && cached_[static_cast<std::size_t>(next)] == token) continue;
      cached_.resize(static_cast<std::size_t>(next));
      cache_.Truncate(next);
      cached_.push_back(token);
      shared = next;
      break;
    }
    rows = 1;
    constexpr std::size_t kAgreed = 2;
    if (out.size() == kAgreed && hint.size() > kAgreed &&
        std::equal(out.begin(), out.end(), hint.begin())) {
      const auto rest = hint.subspan(
          kAgreed, std::min({hint.size() - kAgreed, static_cast<std::size_t>(kMaxRows - 1),
                             static_cast<std::size_t>(cache_.capacity() - shared - 1)}));
      cached_.insert(cached_.end(), rest.begin(), rest.end());
      rows += static_cast<std::int64_t>(rest.size());
    }
  }
}

std::int64_t DraftPlanner::Choose(std::span<const double> chances) const {
  double best = 1.0 / PassSeconds(1);
  double tokens = 1.0;
  std::int64_t count = 0;
  for (std::size_t i = 0; i < chances.size(); ++i) {
    tokens += chances[i];
    const auto guesses = static_cast<std::int64_t>(i + 1);
    const double rate = tokens / PassSeconds(guesses + 1);
    if (rate > best) {
      best = rate;
      count = guesses;
    }
  }
  return count;
}

void DraftPlanner::RecordPass(std::int64_t tokens, double seconds) {
  double& known = pass_seconds_[std::min(SizeClass(tokens), kSizes - 1)];
  known = known == 0.0 ? seconds : 0.7 * known + 0.3 * seconds;
}

double DraftPlanner::PassSeconds(std::int64_t tokens) const {
  // Relative times with tile kernels, scaled to the nearest size measured, so
  // that every size looks worth a try until it was tried.
  constexpr std::array<double, kSizes> kTypical = {1.0, 1.6, 1.6,  1.6,  1.6,  2.1,
                                                   4.2, 8.0, 16.0, 32.0, 64.0, 128.0};
  const std::size_t size = std::min(SizeClass(tokens), kSizes - 1);
  for (std::size_t distance = 0; distance < kSizes; ++distance) {
    for (const std::size_t near : {size - distance, size + distance}) {
      if (near < kSizes && pass_seconds_[near] > 0.0) {
        return pass_seconds_[near] * kTypical[size] / kTypical[near];
      }
    }
  }
  return kTypical[size] * kUnmeasuredSeconds;
}

}  // namespace rml::llm

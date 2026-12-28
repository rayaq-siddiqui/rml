#include "rml/llm/drafter.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>

#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

// The cost of a pass over 2^i tokens relative to one token, before any was
// timed: what Qwen3 8B takes on a four-core Sapphire Rapids Xeon.
constexpr double kRelativeCost[] = {1.0, 1.2, 1.4, 1.8, 2.6, 3.7, 6.6, 13.0};

// Weight of the newest timing, and of the newest observation against older
// ones: about the last fifty count.
constexpr double kNewest = 0.3;
constexpr double kMemory = 0.98;

std::size_t LookupBucket(std::int64_t length) {
  const auto n = static_cast<std::uint64_t>(std::clamp<std::int64_t>(length, 1, 32));
  return static_cast<std::size_t>(std::bit_width(n) - 1);
}

std::size_t DraftBucket(float q) {
  constexpr float kEdges[] = {0.35f, 0.5f, 0.65f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
  return static_cast<std::size_t>(std::upper_bound(std::begin(kEdges), std::end(kEdges), q) -
                                  std::begin(kEdges));
}

template <class Rate>
void Record(Rate& rate, bool held) {
  rate.held = rate.held * kMemory + (held ? 1.0 : 0.0);
  rate.total = rate.total * kMemory + 1.0;
}

}  // namespace

LookupMatch FindSuffix(std::span<const TokenId> context, std::int64_t max_length) {
  LookupMatch best;
  if (context.size() < 2) return best;
  const std::size_t last = context.size() - 1;
  for (std::size_t end = last; end-- > 0;) {
    if (context[end] != context[last]) continue;
    std::size_t length = 1;
    while (length <= end && length < static_cast<std::size_t>(max_length) &&
           context[end - length] == context[last - length]) {
      ++length;
    }
    if (static_cast<std::int64_t>(length) > best.length) {
      best = {static_cast<std::int64_t>(length), end + 1};
      if (best.length == max_length) break;
    }
  }
  return best;
}

void DraftPolicy::RecordPass(std::int64_t tokens, double seconds) {
  const auto n = static_cast<std::uint64_t>(std::max<std::int64_t>(tokens, 1));
  const std::size_t low = static_cast<std::size_t>(std::bit_width(n)) - 1;
  if (low + 1 >= kSizes) return;
  // Credit the nearer power of two with what it would have taken.
  const std::size_t bucket = tokens * 2 >= (std::int64_t{3} << low) ? low + 1 : low;
  const double expected = PassSeconds(tokens);
  const double sample = expected > 0.0 ? SizeSeconds(bucket) * seconds / expected : seconds;
  double& slot = seconds_[bucket];
  slot = slot > 0.0 ? slot + kNewest * (sample - slot) : sample;
}

double DraftPolicy::SizeSeconds(std::size_t bucket) const {
  if (seconds_[bucket] > 0.0) return seconds_[bucket];
  // Scale the nearest measured size.
  for (std::size_t distance = 1; distance < kSizes; ++distance) {
    if (bucket >= distance && seconds_[bucket - distance] > 0.0) {
      return seconds_[bucket - distance] * kRelativeCost[bucket] / kRelativeCost[bucket - distance];
    }
    if (bucket + distance < kSizes && seconds_[bucket + distance] > 0.0) {
      return seconds_[bucket + distance] * kRelativeCost[bucket] / kRelativeCost[bucket + distance];
    }
  }
  return 0.0;
}

double DraftPolicy::PassSeconds(std::int64_t tokens) const {
  const auto n = static_cast<std::uint64_t>(std::max<std::int64_t>(tokens, 1));
  const std::size_t low = std::min(static_cast<std::size_t>(std::bit_width(n)) - 1, kSizes - 2);
  const double size = static_cast<double>(std::int64_t{1} << low);
  const double along = (static_cast<double>(n) - size) / size;
  const double a = SizeSeconds(low);
  return a + (SizeSeconds(low + 1) - a) * along;
}

double DraftPolicy::LookupChance(std::int64_t length) const {
  if (length <= 0) return 0.0;
  const Rate& rate = lookup_[LookupBucket(length)];
  return rate.held / rate.total;
}

double DraftPolicy::DraftChance(float q) const {
  const Rate& rate = draft_[DraftBucket(q)];
  return rate.held / rate.total;
}

void DraftPolicy::RecordLookup(std::int64_t length, bool held) {
  Record(lookup_[LookupBucket(length)], held);
}

void DraftPolicy::RecordDraft(float q, bool held) { Record(draft_[DraftBucket(q)], held); }

std::int64_t DraftPolicy::BestLength(std::span<const double> chances) const {
  const double plain = PassSeconds(1);
  if (plain <= 0.0) return static_cast<std::int64_t>(chances.size());
  double best_rate = 1.0 / plain;
  std::int64_t best = 0;
  double survives = 1.0;
  double tokens = 1.0;
  for (std::size_t i = 0; i < chances.size(); ++i) {
    survives *= chances[i];
    tokens += survives;
    const auto length = static_cast<std::int64_t>(i) + 1;
    const double rate = tokens / PassSeconds(length + 1);
    if (rate > best_rate) {
      best_rate = rate;
      best = length;
    }
  }
  return best;
}

}  // namespace rml::llm

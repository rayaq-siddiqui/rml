#include "rml/llm/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>

#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {

Expected<Sampler> Sampler::Create(const SamplerConfig& config, std::int64_t vocab_size) {
  if (vocab_size <= 0) {
    return InvalidArgumentError("sampler: vocabulary size must be positive");
  }
  if (!(config.temperature >= 0.0f) || !std::isfinite(config.temperature)) {
    return InvalidArgumentError("sampler: temperature must be finite and non-negative");
  }
  if (config.top_k < 0) {
    return InvalidArgumentError("sampler: top_k must be non-negative");
  }
  if (!(config.top_p > 0.0f && config.top_p <= 1.0f)) {
    return InvalidArgumentError("sampler: top_p must be in (0, 1]");
  }
  if (!(config.min_p >= 0.0f && config.min_p < 1.0f)) {
    return InvalidArgumentError("sampler: min_p must be in [0, 1)");
  }
  if (!(config.repetition_penalty > 0.0f) || !std::isfinite(config.repetition_penalty)) {
    return InvalidArgumentError("sampler: repetition_penalty must be positive");
  }
  if (config.penalty_window < 0) {
    return InvalidArgumentError("sampler: penalty_window must be non-negative");
  }
  return Sampler(config, vocab_size);
}

Sampler::Sampler(const SamplerConfig& config, std::int64_t vocab_size)
    : config_(config),
      generator_(config.seed),
      logits_(static_cast<std::size_t>(vocab_size)),
      candidates_(static_cast<std::size_t>(vocab_size)),
      probs_(static_cast<std::size_t>(vocab_size)),
      penalized_(static_cast<std::size_t>(vocab_size)) {}

void Sampler::ApplyRepetitionPenalty(std::span<const TokenId> history) {
  if (config_.penalty_window > 0 &&
      history.size() > static_cast<std::size_t>(config_.penalty_window)) {
    history = history.last(static_cast<std::size_t>(config_.penalty_window));
  }
  const float penalty = config_.repetition_penalty;
  for (TokenId token : history) {
    RML_CHECK(token >= 0 && static_cast<std::size_t>(token) < logits_.size());
    const auto t = static_cast<std::size_t>(token);
    if (penalized_[t] != 0) {
      continue;
    }
    penalized_[t] = 1;
    logits_[t] = logits_[t] > 0.0f ? logits_[t] / penalty : logits_[t] * penalty;
  }
  for (TokenId token : history) {
    penalized_[static_cast<std::size_t>(token)] = 0;
  }
}

bool Sampler::Better(TokenId a, TokenId b) const {
  const float la = logits_[static_cast<std::size_t>(a)];
  const float lb = logits_[static_cast<std::size_t>(b)];
  return la > lb || (la == lb && a < b);
}

TokenId Sampler::Sample(std::span<const float> logits, std::span<const TokenId> history) {
  RML_CHECK(logits.size() == logits_.size());
  std::copy(logits.begin(), logits.end(), logits_.begin());
  if (config_.repetition_penalty != 1.0f) {
    ApplyRepetitionPenalty(history);
  }
  const auto vocab = static_cast<std::int64_t>(logits_.size());

  if (config_.temperature == 0.0f) {
    return static_cast<TokenId>(std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
  }

  std::iota(candidates_.begin(), candidates_.end(), TokenId{0});
  std::int64_t count = vocab;
  const auto better = [this](TokenId a, TokenId b) { return Better(a, b); };
  if (config_.top_k > 0 && config_.top_k < vocab) {
    count = config_.top_k;
    std::nth_element(candidates_.begin(), candidates_.begin() + count - 1, candidates_.end(),
                     better);
  }
  const bool sorted = config_.top_p < 1.0f;
  if (sorted) {
    std::sort(candidates_.begin(), candidates_.begin() + count, better);
  }

  // Unnormalized probabilities relative to the best candidate, which gets 1.
  float best = -INFINITY;
  for (std::int64_t i = 0; i < count; ++i) {
    best = std::max(best, logits_[static_cast<std::size_t>(candidates_[i])]);
  }
  const float inv_temperature = 1.0f / config_.temperature;
  double total = 0.0;
  for (std::int64_t i = 0; i < count; ++i) {
    const float logit = logits_[static_cast<std::size_t>(candidates_[i])];
    probs_[i] = std::exp((logit - best) * inv_temperature);
    total += probs_[i];
  }

  if (sorted) {
    const double target = static_cast<double>(config_.top_p) * total;
    double cumulative = 0.0;
    std::int64_t kept = 0;
    while (kept < count) {
      cumulative += probs_[kept++];
      if (cumulative >= target) {
        break;
      }
    }
    count = kept;
    total = cumulative;
  }

  if (config_.min_p > 0.0f) {
    std::int64_t kept = 0;
    total = 0.0;
    for (std::int64_t i = 0; i < count; ++i) {
      if (probs_[i] >= config_.min_p) {
        candidates_[kept] = candidates_[i];
        probs_[kept] = probs_[i];
        total += probs_[i];
        ++kept;
      }
    }
    count = kept;
  }

  const double target = generator_.NextDouble() * total;
  double cumulative = 0.0;
  for (std::int64_t i = 0; i < count; ++i) {
    cumulative += probs_[i];
    if (target < cumulative) {
      return candidates_[i];
    }
  }
  return candidates_[count - 1];
}

}  // namespace rml::llm

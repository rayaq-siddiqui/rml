#include "rml/llm/speculative.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/generation.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {

namespace internal {

TokenId AcceptOrResample(std::span<const float> p, std::span<float> q, TokenId drafted,
                         Sampler& sampler, bool& accepted) {
  const auto x = static_cast<std::size_t>(drafted);
  // u < p(x) / q(x), without dividing; q(x) > 0 because x was drawn from q.
  accepted = sampler.Uniform() * q[x] < p[x];
  if (accepted) {
    return drafted;
  }
  double mass = 0.0;
  for (std::size_t i = 0; i < q.size(); ++i) {
    q[i] = std::max(0.0f, p[i] - q[i]);
    mass += q[i];
  }
  // A rejection implies p(x) < q(x), so p exceeds q somewhere; only rounding
  // can leave no residual mass, and then p itself is the right answer.
  if (!(mass > 0.0)) {
    std::copy(p.begin(), p.end(), q.begin());
  }
  return sampler.Draw(q);
}

}  // namespace internal

Expected<SpeculativeSession> SpeculativeSession::Create(
    DecoderLM& target, DecoderLM& draft, const SamplerConfig& sampler, std::int64_t context_size,
    std::int64_t num_draft, std::vector<TokenId> stop_ids, DType kv_dtype) {
  if (target.config().vocab_size != draft.config().vocab_size) {
    return InvalidArgumentError("speculative: the draft and target vocabularies differ");
  }
  if (num_draft <= 0) {
    return InvalidArgumentError("speculative: num_draft must be positive");
  }
  RML_ASSIGN_OR_RETURN(Sampler s, Sampler::Create(sampler, target.config().vocab_size));
  RML_ASSIGN_OR_RETURN(KvCache target_cache, target.NewCache(context_size, kv_dtype));
  RML_ASSIGN_OR_RETURN(KvCache draft_cache, draft.NewCache(context_size, kv_dtype));
  return SpeculativeSession(target, draft, std::move(s), std::move(target_cache),
                            std::move(draft_cache), num_draft, std::move(stop_ids));
}

SpeculativeSession::SpeculativeSession(DecoderLM& target, DecoderLM& draft, Sampler sampler,
                                       KvCache target_cache, KvCache draft_cache,
                                       std::int64_t num_draft, std::vector<TokenId> stop_ids)
    : target_(&target),
      draft_(&draft),
      sampler_(std::move(sampler)),
      target_cache_(std::move(target_cache)),
      draft_cache_(std::move(draft_cache)),
      num_draft_(num_draft),
      stop_ids_(std::move(stop_ids)) {
  const auto vocab = static_cast<std::size_t>(target.config().vocab_size);
  const auto draft_rows = static_cast<std::size_t>(num_draft);
  draft_logits_.resize(vocab);
  target_logits_.resize((draft_rows + 1) * vocab);
  draft_probs_.resize(draft_rows * vocab);
  target_probs_.resize(vocab);
  drafted_.reserve(draft_rows);
  tokens_.reserve(static_cast<std::size_t>(target_cache_.capacity()) + draft_rows + 1);
}

bool SpeculativeSession::IsStop(TokenId token) const {
  return std::find(stop_ids_.begin(), stop_ids_.end(), token) != stop_ids_.end();
}

void SpeculativeSession::Reset() {
  target_cache_.Clear();
  draft_cache_.Clear();
  tokens_.clear();
  stats_ = {};
}

void SpeculativeSession::TruncateContext(std::size_t size) {
  tokens_.resize(size);
  const auto cached = static_cast<std::int64_t>(size) - 1;
  target_cache_.Truncate(std::min(target_cache_.size(), cached));
  draft_cache_.Truncate(std::min(draft_cache_.size(), cached));
}

Status SpeculativeSession::Round(std::int64_t num_draft) {
  const auto vocab = draft_logits_.size();
  const std::size_t context = tokens_.size();

  drafted_.clear();
  if (num_draft > 0) {
    const auto behind = static_cast<std::ptrdiff_t>(draft_cache_.size());
    RML_RETURN_IF_ERROR(draft_->Forward(std::span<const TokenId>(tokens_).subspan(behind),
                                        draft_cache_, draft_logits_));
  }
  for (std::int64_t i = 0; i < num_draft; ++i) {
    const std::span<float> q =
        std::span<float>(draft_probs_).subspan(static_cast<std::size_t>(i) * vocab, vocab);
    sampler_.Distribution(draft_logits_, tokens_, q);
    const TokenId token = sampler_.Draw(q);
    drafted_.push_back(token);
    tokens_.push_back(token);
    if (i + 1 < num_draft) {
      RML_RETURN_IF_ERROR(
          draft_->Forward(std::span<const TokenId>(&token, 1), draft_cache_, draft_logits_));
    }
  }

  const auto rows = static_cast<std::size_t>(num_draft) + 1;
  RML_RETURN_IF_ERROR(target_->Forward(std::span<const TokenId>(tokens_).last(rows), target_cache_,
                                       std::span<float>(target_logits_).first(rows * vocab),
                                       /*all_logits=*/true));
  tokens_.resize(context);

  ++stats_.rounds;
  stats_.drafted_tokens += num_draft;
  for (std::size_t i = 0; i < rows; ++i) {
    sampler_.Distribution(std::span<const float>(target_logits_).subspan(i * vocab, vocab), tokens_,
                          target_probs_);
    if (i == drafted_.size()) {
      tokens_.push_back(sampler_.Draw(target_probs_));
      break;
    }
    bool accepted = false;
    tokens_.push_back(internal::AcceptOrResample(
        target_probs_, std::span<float>(draft_probs_).subspan(i * vocab, vocab), drafted_[i],
        sampler_, accepted));
    if (!accepted) {
      break;
    }
    ++stats_.accepted_tokens;
  }
  TruncateContext(tokens_.size());
  return OkStatus();
}

Expected<StopReason> SpeculativeSession::Generate(std::span<const TokenId> prompt,
                                                  std::int64_t max_new_tokens,
                                                  const std::function<bool(TokenId)>& on_token) {
  if (prompt.empty() || max_new_tokens <= 0) {
    return InvalidArgumentError("generate: needs a prompt and a positive max_new_tokens");
  }
  const std::int64_t capacity = target_cache_.capacity();
  if (static_cast<std::int64_t>(prompt.size()) > capacity) {
    return OutOfRangeError("generate: the prompt is longer than the context");
  }

  const auto shared = static_cast<std::size_t>(
      std::mismatch(tokens_.begin(), tokens_.end(), prompt.begin(), prompt.end()).first -
      tokens_.begin());
  const auto reused =
      std::min({shared, prompt.size() - 1, static_cast<std::size_t>(target_cache_.size())});
  TruncateContext(reused + 1);
  tokens_.assign(prompt.begin(), prompt.end());
  if (reused + 1 < prompt.size()) {
    RML_RETURN_IF_ERROR(
        target_->Forward(prompt.subspan(reused, prompt.size() - 1 - reused), target_cache_,
                         std::span<float>(target_logits_).first(draft_logits_.size())));
  }

  stats_ = {};
  for (;;) {
    // The last context token still needs a cache slot.
    const auto context = static_cast<std::int64_t>(tokens_.size());
    if (context > capacity) {
      TruncateContext(tokens_.size());
      return StopReason::kContextFull;
    }
    const std::int64_t num_draft =
        std::min({num_draft_, max_new_tokens - stats_.generated_tokens - 1, capacity - context});
    RML_RETURN_IF_ERROR(Round(num_draft));
    for (auto i = static_cast<std::size_t>(context); i < tokens_.size(); ++i) {
      const TokenId token = tokens_[i];
      if (IsStop(token)) {
        TruncateContext(i);
        return StopReason::kStopToken;
      }
      ++stats_.generated_tokens;
      if (!on_token(token)) {
        TruncateContext(i + 1);
        return StopReason::kCallerStopped;
      }
      if (stats_.generated_tokens == max_new_tokens) {
        TruncateContext(i + 1);
        return StopReason::kMaxTokens;
      }
    }
  }
}

}  // namespace rml::llm

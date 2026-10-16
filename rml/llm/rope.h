#ifndef RML_LLM_ROPE_H_
#define RML_LLM_ROPE_H_

// Rotary position embeddings: each pair of query/key dimensions is rotated by
// an angle proportional to the token's position.
// https://rayaq.ca/ml-models/positional-encoding
//
// Pair i turns at inv_freq[i] = theta^(-2i / head_dim) radians per position,
// so q·k depends only on the distance between the two tokens. The scaling
// schemes stretch the slow (long-wavelength) pairs so a model trained on a
// short context reads positions beyond it.

#include <cstdint>
#include <span>
#include <vector>

#include "rml/core/status.h"
#include "rml/llm/config.h"

namespace rml::llm {

// Which dimensions form a rotating pair.
enum class RopeStyle {
  // (i, i + head_dim/2): Hugging Face's rotate_half, and GGUF's Qwen models.
  kHalf,
  // (2i, 2i + 1): GGUF Llama files, whose converter permutes the q and k
  // projection rows into this order.
  kInterleaved,
};

class Rope {
 public:
  // `freq_factors` (head_dim / 2 divisors of inv_freq) is required for
  // kFrequencyFactors and ignored otherwise.
  static Expected<Rope> Create(const ModelConfig& config, RopeStyle style,
                               std::span<const float> freq_factors = {});

  std::int64_t head_dim() const { return head_dim_; }
  const std::vector<float>& inv_freq() const { return inv_freq_; }
  // YaRN's magnitude correction, folded into cos and sin; 1 otherwise.
  float attention_factor() const { return attention_factor_; }

  // cos and sin of every pair's angle at `position`, head_dim / 2 each.
  void Angles(std::int64_t position, std::span<float> cos, std::span<float> sin) const;
  // Rotates `num_heads` consecutive heads of `x` in place.
  void Apply(float* x, std::int64_t num_heads, std::span<const float> cos,
             std::span<const float> sin) const;

 private:
  Rope(std::int64_t head_dim, RopeStyle style, std::vector<float> inv_freq, float attention_factor)
      : head_dim_(head_dim),
        style_(style),
        inv_freq_(std::move(inv_freq)),
        attention_factor_(attention_factor) {}

  std::int64_t head_dim_;
  RopeStyle style_;
  std::vector<float> inv_freq_;
  float attention_factor_;
};

}  // namespace rml::llm

#endif  // RML_LLM_ROPE_H_

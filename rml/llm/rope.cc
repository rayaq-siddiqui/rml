#include "rml/llm/rope.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/llm/config.h"

namespace rml::llm {
namespace {

// Llama 3.1: wavelengths shorter than original / high_freq_factor keep their
// frequency, those longer than original / low_freq_factor are divided by
// `factor`, and the band between blends the two.
void ScaleLlama3(const RopeScaling& s, std::vector<float>& inv_freq) {
  const float original = static_cast<float>(s.original_max_position);
  const float low_freq_wavelen = original / s.low_freq_factor;
  const float high_freq_wavelen = original / s.high_freq_factor;
  for (float& f : inv_freq) {
    const float wavelen = 2.0f * std::numbers::pi_v<float> / f;
    if (wavelen > low_freq_wavelen) {
      f /= s.factor;
    } else if (wavelen >= high_freq_wavelen) {
      const float smooth =
          (original / wavelen - s.low_freq_factor) / (s.high_freq_factor - s.low_freq_factor);
      f = (1.0f - smooth) * f / s.factor + smooth * f;
    }
  }
}

// The (fractional) pair index whose wavelength fits `num_rotations` times in
// the original context.
float CorrectionDim(float num_rotations, std::int64_t head_dim, float theta,
                    std::int64_t original) {
  return static_cast<float>(head_dim) *
         std::log(static_cast<float>(original) /
                  (num_rotations * 2.0f * std::numbers::pi_v<float>)) /
         (2.0f * std::log(theta));
}

// YaRN: pairs that turn more than beta_fast times over the original context
// keep their frequency, those turning fewer than beta_slow times are
// interpolated by `factor`, with a linear ramp between.
float ScaleYarn(const RopeScaling& s, std::int64_t head_dim, float theta,
                std::vector<float>& inv_freq) {
  const std::int64_t half = head_dim / 2;
  float low = std::floor(CorrectionDim(s.beta_fast, head_dim, theta, s.original_max_position));
  float high = std::ceil(CorrectionDim(s.beta_slow, head_dim, theta, s.original_max_position));
  low = std::max(low, 0.0f);
  high = std::min(high, static_cast<float>(head_dim - 1));
  if (low == high) {
    high += 0.001f;
  }
  for (std::int64_t i = 0; i < half; ++i) {
    const float ramp = std::clamp((static_cast<float>(i) - low) / (high - low), 0.0f, 1.0f);
    const float extrapolation = inv_freq[static_cast<std::size_t>(i)];
    const float interpolation = extrapolation / s.factor;
    inv_freq[static_cast<std::size_t>(i)] = interpolation * ramp + extrapolation * (1.0f - ramp);
  }
  return s.factor <= 1.0f ? 1.0f : 0.1f * std::log(s.factor) + 1.0f;
}

}  // namespace

Expected<Rope> Rope::Create(const ModelConfig& config, RopeStyle style,
                            std::span<const float> freq_factors) {
  const std::int64_t head_dim = config.head_dim;
  if (head_dim <= 0 || head_dim % 2 != 0) {
    return InvalidArgumentError("rope needs an even head_dim");
  }
  const std::int64_t half = head_dim / 2;
  std::vector<float> inv_freq(static_cast<std::size_t>(half));
  for (std::int64_t i = 0; i < half; ++i) {
    inv_freq[static_cast<std::size_t>(i)] =
        1.0f /
        std::pow(config.rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
  }
  float attention_factor = 1.0f;
  const RopeScaling& s = config.rope_scaling;
  switch (s.type) {
    case RopeScalingType::kNone:
      break;
    case RopeScalingType::kLinear:
      for (float& f : inv_freq) f /= s.factor;
      break;
    case RopeScalingType::kLlama3:
      ScaleLlama3(s, inv_freq);
      break;
    case RopeScalingType::kFrequencyFactors:
      if (static_cast<std::int64_t>(freq_factors.size()) != half) {
        return InvalidArgumentError("rope frequency factors have " +
                                    std::to_string(freq_factors.size()) + " entries, expected " +
                                    std::to_string(half));
      }
      for (std::int64_t i = 0; i < half; ++i) {
        inv_freq[static_cast<std::size_t>(i)] /= freq_factors[static_cast<std::size_t>(i)];
      }
      break;
    case RopeScalingType::kYarn:
      attention_factor = ScaleYarn(s, head_dim, config.rope_theta, inv_freq);
      break;
  }
  return Rope(head_dim, style, std::move(inv_freq), attention_factor);
}

void Rope::Angles(std::int64_t position, std::span<float> cos, std::span<float> sin) const {
  RML_DCHECK(cos.size() == inv_freq_.size() && sin.size() == inv_freq_.size(), "bad sizes");
  for (std::size_t i = 0; i < inv_freq_.size(); ++i) {
    const float angle = static_cast<float>(position) * inv_freq_[i];
    cos[i] = std::cos(angle) * attention_factor_;
    sin[i] = std::sin(angle) * attention_factor_;
  }
}

void Rope::Apply(float* x, std::int64_t num_heads, std::span<const float> cos,
                 std::span<const float> sin) const {
  const std::int64_t half = head_dim_ / 2;
  const std::int64_t stride = style_ == RopeStyle::kHalf ? 1 : 2;
  const std::int64_t partner = style_ == RopeStyle::kHalf ? half : 1;
  for (std::int64_t h = 0; h < num_heads; ++h) {
    float* head = x + h * head_dim_;
    for (std::int64_t i = 0; i < half; ++i) {
      float& a = head[i * stride];
      float& b = head[i * stride + partner];
      const float c = cos[static_cast<std::size_t>(i)];
      const float s = sin[static_cast<std::size_t>(i)];
      const float a0 = a;
      a = a0 * c - b * s;
      b = b * c + a0 * s;
    }
  }
}

}  // namespace rml::llm

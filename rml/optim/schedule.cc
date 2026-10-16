#include "rml/optim/schedule.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>

#include "rml/core/check.h"

namespace rml::optim {
namespace {

// From `start` at pct = 0 to `end` at pct = 1 along half a cosine.
float CosineAnneal(float start, float end, double pct) {
  pct = std::clamp(pct, 0.0, 1.0);
  return static_cast<float>(end + (start - end) * 0.5 * (1 + std::cos(std::numbers::pi * pct)));
}

}  // namespace

float WarmupCosine(std::int64_t step, float base_lr, std::int64_t warmup_steps,
                   std::int64_t total_steps, float min_lr) {
  RML_CHECK(step >= 0 && warmup_steps >= 0 && total_steps > warmup_steps,
            "WarmupCosine needs 0 <= warmup_steps < total_steps and step >= 0");
  if (step < warmup_steps) {
    return base_lr * static_cast<float>(step + 1) / static_cast<float>(warmup_steps);
  }
  return CosineAnneal(
      base_lr, min_lr,
      static_cast<double>(step - warmup_steps) / static_cast<double>(total_steps - warmup_steps));
}

float StepDecay(std::int64_t step, float base_lr, std::int64_t step_size, float gamma) {
  RML_CHECK(step >= 0 && step_size > 0, "StepDecay needs step >= 0 and step_size > 0");
  return base_lr * std::pow(gamma, static_cast<float>(step / step_size));
}

float OneCycle(std::int64_t step, float max_lr, std::int64_t total_steps, OneCycleOptions options) {
  RML_CHECK(step >= 0 && total_steps >= 2, "OneCycle needs step >= 0 and total_steps >= 2");
  RML_CHECK(options.pct_start > 0 && options.pct_start < 1, "pct_start must be in (0, 1)");
  const float initial = max_lr / options.div_factor;
  const float final_lr = initial / options.final_div_factor;
  const double peak = std::max(1.0, options.pct_start * static_cast<double>(total_steps) - 1);
  const double last = static_cast<double>(total_steps - 1);
  const double s = static_cast<double>(step);
  if (s <= peak) return CosineAnneal(initial, max_lr, s / peak);
  return CosineAnneal(max_lr, final_lr, (s - peak) / std::max(1.0, last - peak));
}

}  // namespace rml::optim

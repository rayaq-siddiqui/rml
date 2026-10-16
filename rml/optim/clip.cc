#include "rml/optim/clip.h"

#include <cmath>
#include <span>

#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/ops.h"
#include "rml/core/tensor.h"

namespace rml::optim {

float ClipGradNorm(std::span<const autograd::Variable> params, float max_norm) {
  RML_CHECK(max_norm > 0, "max_norm must be positive");
  double total = 0;
  for (const autograd::Variable& p : params) {
    if (p.grad().defined()) total += SumAll(Square(p.grad()));
  }
  const float norm = static_cast<float>(std::sqrt(total));
  if (norm > max_norm) {
    // The 1e-6 keeps the clipped norm just under max_norm despite rounding.
    const float scale = max_norm / (norm + 1e-6f);
    for (autograd::Variable p : params) {
      if (p.grad().defined()) p.set_grad(Mul(p.grad(), scale));
    }
  }
  return norm;
}

void ClipGradValue(std::span<const autograd::Variable> params, float clip) {
  RML_CHECK(clip > 0, "clip must be positive");
  for (autograd::Variable p : params) {
    if (p.grad().defined()) p.set_grad(Clamp(p.grad(), -clip, clip));
  }
}

}  // namespace rml::optim

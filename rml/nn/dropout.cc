#include "rml/nn/dropout.h"

#include <cstdint>
#include <string>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/ops.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"

namespace rml::nn {

Dropout::Dropout(float p, std::uint64_t seed) : p_(p), gen_(seed) {
  RML_CHECK(p >= 0 && p < 1, "Dropout probability must be in [0, 1), got " + std::to_string(p));
}

Variable Dropout::Forward(const Variable& x) {
  if (!is_training() || p_ == 0) return x;
  const Tensor keep = random::Bernoulli(Tensor::Full(x.shape(), 1 - p_)).Sample(gen_);
  return autograd::Mul(x, Variable(Mul(keep, 1 / (1 - p_))));
}

}  // namespace rml::nn

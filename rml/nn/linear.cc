#include "rml/nn/linear.h"

#include <cmath>
#include <cstdint>
#include <string>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::nn {

Linear::Linear(std::int64_t in_features, std::int64_t out_features, random::Generator& gen,
               LinearOptions options) {
  RML_CHECK(in_features > 0 && out_features > 0, "Linear needs positive sizes, got " +
                                                     std::to_string(in_features) + " -> " +
                                                     std::to_string(out_features));
  const float bound = 1.0f / std::sqrt(static_cast<float>(in_features));
  weight_ = RegisterParameter(
      "weight", random::Uniform(Shape{out_features, in_features}, gen, -bound, bound));
  if (options.bias) {
    bias_ = RegisterParameter("bias", random::Uniform(Shape{out_features}, gen, -bound, bound));
  }
}

Variable Linear::Forward(const Variable& x) {
  RML_CHECK(x.rank() >= 1 && x.dim(-1) == in_features(), "Linear expects last dimension " +
                                                             std::to_string(in_features()) +
                                                             ", got shape " + x.shape().ToString());
  Variable y = autograd::MatMul(x, autograd::Transpose(weight_, 0, 1));
  return bias_.defined() ? y + bias_ : y;
}

}  // namespace rml::nn

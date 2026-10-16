#include "rml/optim/rmsprop.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/optim/optimizer.h"

namespace rml::optim {

RmsProp::RmsProp(std::vector<Variable> params, RmsPropOptions options)
    : Optimizer(std::move(params), options.lr), options_(options) {
  RML_CHECK(options.alpha >= 0 && options.alpha < 1, "alpha must be in [0, 1)");
  RML_CHECK(options.eps > 0, "eps must be positive");
  square_slot_ = AddSlot("square_avg");
  momentum_slot_ = AddSlot("momentum");
}

void RmsProp::Update(std::size_t index, float* param, const float* grad, std::int64_t n) {
  const float lr = this->lr();
  const float alpha = options_.alpha;
  float* v = State(square_slot_, index);
  float* buf = options_.momentum > 0 ? State(momentum_slot_, index) : nullptr;
  for (std::int64_t i = 0; i < n; ++i) {
    const float g = grad[i] + options_.weight_decay * param[i];
    v[i] = alpha * v[i] + (1 - alpha) * g * g;
    const float d = g / (std::sqrt(v[i]) + options_.eps);
    if (buf != nullptr) {
      buf[i] = options_.momentum * buf[i] + d;
      param[i] -= lr * buf[i];
    } else {
      param[i] -= lr * d;
    }
  }
}

}  // namespace rml::optim

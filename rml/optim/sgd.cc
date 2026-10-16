#include "rml/optim/sgd.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/optim/optimizer.h"

namespace rml::optim {

Sgd::Sgd(std::vector<Variable> params, SgdOptions options)
    : Optimizer(std::move(params), options.lr), options_(options) {
  RML_CHECK(options.momentum >= 0 && options.weight_decay >= 0,
            "momentum and weight_decay must be non-negative");
  RML_CHECK(!options.nesterov || (options.momentum > 0 && options.dampening == 0),
            "Nesterov momentum needs momentum > 0 and no dampening");
  momentum_slot_ = AddSlot("momentum");
}

void Sgd::Update(std::size_t index, float* param, const float* grad, std::int64_t n) {
  const float lr = this->lr();
  const float mu = options_.momentum;
  const float wd = options_.weight_decay;
  if (mu == 0) {
    for (std::int64_t i = 0; i < n; ++i) param[i] -= lr * (grad[i] + wd * param[i]);
    return;
  }
  const bool first = IsFresh(momentum_slot_, index);
  float* buf = State(momentum_slot_, index);
  for (std::int64_t i = 0; i < n; ++i) {
    const float g = grad[i] + wd * param[i];
    buf[i] = first ? g : mu * buf[i] + (1 - options_.dampening) * g;
    param[i] -= lr * (options_.nesterov ? g + mu * buf[i] : buf[i]);
  }
}

}  // namespace rml::optim

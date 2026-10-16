#include "rml/optim/adam.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/optim/optimizer.h"

namespace rml::optim {

Adam::Adam(std::vector<Variable> params, AdamOptions options)
    : Adam(std::move(params), options, /*decoupled_weight_decay=*/false) {}

Adam::Adam(std::vector<Variable> params, AdamOptions options, bool decoupled_weight_decay)
    : Optimizer(std::move(params), options.lr),
      options_(options),
      decoupled_(decoupled_weight_decay) {
  RML_CHECK(options.beta1 >= 0 && options.beta1 < 1 && options.beta2 >= 0 && options.beta2 < 1,
            "Adam betas must be in [0, 1)");
  RML_CHECK(options.eps > 0 && options.weight_decay >= 0,
            "eps must be positive and weight_decay non-negative");
  m_slot_ = AddSlot("exp_avg");
  v_slot_ = AddSlot("exp_avg_sq");
}

void Adam::Update(std::size_t index, float* param, const float* grad, std::int64_t n) {
  const float lr = this->lr();
  const float b1 = options_.beta1;
  const float b2 = options_.beta2;
  const double t = static_cast<double>(step_count());
  const float correction1 = static_cast<float>(1 - std::pow(b1, t));
  const float correction2 = static_cast<float>(1 - std::pow(b2, t));
  const float wd = options_.weight_decay;
  float* m = State(m_slot_, index);
  float* v = State(v_slot_, index);
  for (std::int64_t i = 0; i < n; ++i) {
    float g = grad[i];
    if (decoupled_) {
      param[i] -= lr * wd * param[i];
    } else {
      g += wd * param[i];
    }
    m[i] = b1 * m[i] + (1 - b1) * g;
    v[i] = b2 * v[i] + (1 - b2) * g * g;
    param[i] -= lr * (m[i] / correction1) / (std::sqrt(v[i] / correction2) + options_.eps);
  }
}

AdamW::AdamW(std::vector<Variable> params, AdamWOptions options)
    : Adam(std::move(params),
           {.lr = options.lr,
            .beta1 = options.beta1,
            .beta2 = options.beta2,
            .eps = options.eps,
            .weight_decay = options.weight_decay},
           /*decoupled_weight_decay=*/true) {}

}  // namespace rml::optim

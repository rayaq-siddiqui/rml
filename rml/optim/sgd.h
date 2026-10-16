#ifndef RML_OPTIM_SGD_H_
#define RML_OPTIM_SGD_H_

// Stochastic gradient descent with momentum and Nesterov momentum.
// https://rayaq.ca/ml-models/optimizers
//
// With g the gradient plus weight_decay * p, each step is
//   b = momentum * b + (1 - dampening) * g   (b = g on the first step)
//   d = g + momentum * b   (Nesterov) or   d = b
//   p = p - lr * d
// Momentum averages gradients over about 1 / (1 - momentum) steps, damping
// oscillation across a ravine while speeding travel along it; Nesterov
// evaluates the step as if the momentum had already been applied.

#include <vector>

#include "rml/autograd/variable.h"
#include "rml/optim/optimizer.h"

namespace rml::optim {

struct SgdOptions {
  float lr = 0.01f;
  float momentum = 0;
  float dampening = 0;
  // L2 regularization: adds weight_decay * p to the gradient.
  float weight_decay = 0;
  bool nesterov = false;
};

class Sgd : public Optimizer {
 public:
  Sgd(std::vector<Variable> params, SgdOptions options = {});

 private:
  void Update(std::size_t index, float* param, const float* grad, std::int64_t n) override;

  SgdOptions options_;
  int momentum_slot_;
};

}  // namespace rml::optim

#endif  // RML_OPTIM_SGD_H_

#ifndef RML_OPTIM_ADAM_H_
#define RML_OPTIM_ADAM_H_

// Adam (Kingma and Ba, 2015) and AdamW (Loshchilov and Hutter, 2019).
// https://rayaq.ca/ml-models/optimizers
//
// Adam keeps running means of the gradient (m) and its square (v), corrects
// both for their zero initialization, and steps by m / sqrt(v): momentum with
// a per-parameter step size.
//   m = beta1 m + (1 - beta1) g,   v = beta2 v + (1 - beta2) g^2
//   p = p - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)
// Adam's weight decay is L2 (added to g), so the adaptive scaling weakens it
// for parameters with large gradients. AdamW decouples it, shrinking
// p by lr * weight_decay * p directly, which is what transformer training uses.

#include <vector>

#include "rml/autograd/variable.h"
#include "rml/optim/optimizer.h"

namespace rml::optim {

struct AdamOptions {
  float lr = 1e-3f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-8f;
  float weight_decay = 0;
};

class Adam : public Optimizer {
 public:
  Adam(std::vector<Variable> params, AdamOptions options = {});

 protected:
  Adam(std::vector<Variable> params, AdamOptions options, bool decoupled_weight_decay);

 private:
  void Update(std::size_t index, float* param, const float* grad, std::int64_t n) override;

  AdamOptions options_;
  bool decoupled_;
  int m_slot_;
  int v_slot_;
};

struct AdamWOptions {
  float lr = 1e-3f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-8f;
  float weight_decay = 0.01f;
};

class AdamW : public Adam {
 public:
  AdamW(std::vector<Variable> params, AdamWOptions options = {});
};

}  // namespace rml::optim

#endif  // RML_OPTIM_ADAM_H_

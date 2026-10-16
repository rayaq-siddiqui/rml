#ifndef RML_OPTIM_RMSPROP_H_
#define RML_OPTIM_RMSPROP_H_

// RMSProp (Hinton, 2012): divide each gradient by a running RMS of its
// recent magnitudes, so every parameter moves at a similar rate whatever its
// gradient scale.
// https://rayaq.ca/ml-models/optimizers
//
//   v = alpha * v + (1 - alpha) * g^2
//   d = g / (sqrt(v) + eps)
//   b = momentum * b + d,  p = p - lr * b   (or p = p - lr * d without momentum)

#include <vector>

#include "rml/autograd/variable.h"
#include "rml/optim/optimizer.h"

namespace rml::optim {

struct RmsPropOptions {
  float lr = 0.01f;
  float alpha = 0.99f;
  float eps = 1e-8f;
  float weight_decay = 0;
  float momentum = 0;
};

class RmsProp : public Optimizer {
 public:
  RmsProp(std::vector<Variable> params, RmsPropOptions options = {});

 private:
  void Update(std::size_t index, float* param, const float* grad, std::int64_t n) override;

  RmsPropOptions options_;
  int square_slot_;
  int momentum_slot_;
};

}  // namespace rml::optim

#endif  // RML_OPTIM_RMSPROP_H_

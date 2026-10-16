#ifndef RML_OPTIM_ACCUMULATION_H_
#define RML_OPTIM_ACCUMULATION_H_

// Gradient accumulation: train with an effective batch of k micro-batches
// when only one micro-batch fits in memory. Backward adds into grad(), so
// scaling each micro-batch's loss by 1/k and stepping every k-th time gives
// exactly the gradient of the mean loss over all k.
// https://rayaq.ca/ml-models/gradient-accumulation
//
//   GradientAccumulator acc(optimizer, 4);
//   for (batch : micro_batches) {
//     (loss(batch) * acc.loss_scale()).Backward();
//     acc.Step();
//   }

#include "rml/optim/optimizer.h"

namespace rml::optim {

class GradientAccumulator {
 public:
  GradientAccumulator(Optimizer& optimizer, int micro_batches);

  float loss_scale() const { return 1.0f / static_cast<float>(micro_batches_); }
  // Counts one micro-batch; on every micro_batches-th call steps the optimizer
  // and zeroes the gradients, returning true.
  bool Step();

 private:
  Optimizer& optimizer_;
  int micro_batches_;
  int pending_ = 0;
};

}  // namespace rml::optim

#endif  // RML_OPTIM_ACCUMULATION_H_

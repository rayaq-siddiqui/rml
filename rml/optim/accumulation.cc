#include "rml/optim/accumulation.h"

#include "rml/core/check.h"
#include "rml/optim/optimizer.h"

namespace rml::optim {

GradientAccumulator::GradientAccumulator(Optimizer& optimizer, int micro_batches)
    : optimizer_(optimizer), micro_batches_(micro_batches) {
  RML_CHECK(micro_batches > 0, "micro_batches must be positive");
}

bool GradientAccumulator::Step() {
  if (++pending_ < micro_batches_) return false;
  optimizer_.Step();
  optimizer_.ZeroGrad();
  pending_ = 0;
  return true;
}

}  // namespace rml::optim

#ifndef RML_OPTIM_OPTIMIZER_H_
#define RML_OPTIM_OPTIMIZER_H_

// The base class for gradient-descent optimizers.
// https://rayaq.ca/ml-models/optimizers
//
// An optimizer holds the parameter Variables (which share storage with the
// model's) and updates their values in place from their gradients. A training
// step is: ZeroGrad(), forward, loss.Backward(), Step().

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::optim {

using autograd::Variable;

class Optimizer {
 public:
  Optimizer(std::vector<Variable> params, float lr);
  virtual ~Optimizer() = default;
  Optimizer(const Optimizer&) = delete;
  Optimizer& operator=(const Optimizer&) = delete;

  // Updates every parameter that has a gradient; parameters without one
  // (unused in this step's graph) are left alone.
  void Step();
  void ZeroGrad();

  float lr() const { return lr_; }
  // Schedules call this before each Step().
  void set_lr(float lr) { lr_ = lr; }
  // Number of Step() calls so far.
  std::int64_t step_count() const { return step_count_; }
  std::span<const Variable> params() const { return params_; }

  // Per-parameter state (momentum buffers, moment estimates) named
  // "<slot>.<parameter index>", plus "step", for checkpoints. State not yet
  // created (no Step() has touched that parameter) is omitted.
  std::vector<std::pair<std::string, Tensor>> NamedState() const;
  // Restores what NamedState() returned; fails if a name or shape does not
  // fit this optimizer's slots and parameters.
  Status LoadState(std::span<const std::pair<std::string, Tensor>> state);

 protected:
  // Declares a named per-parameter buffer, returning its slot id.
  int AddSlot(std::string name);
  // The zero-initialized buffer of `slot` for parameter `index`.
  float* State(int slot, std::size_t index);
  // True until the slot's buffer for `index` has been created.
  bool IsFresh(int slot, std::size_t index) const;

  // Updates the n values of parameter `index` in place from its gradient.
  // step_count() already counts this step.
  virtual void Update(std::size_t index, float* param, const float* grad, std::int64_t n) = 0;

 private:
  struct Slot {
    std::string name;
    std::vector<Tensor> buffers;
  };

  std::vector<Variable> params_;
  float lr_;
  std::int64_t step_count_ = 0;
  std::vector<Slot> slots_;
};

}  // namespace rml::optim

#endif  // RML_OPTIM_OPTIMIZER_H_

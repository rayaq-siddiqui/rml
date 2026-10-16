#ifndef RML_NN_ACTIVATION_H_
#define RML_NN_ACTIVATION_H_

// Activation functions as modules, for use inside Sequential. Each forwards
// to the differentiable op of the same name in rml/autograd/ops.h, where the
// derivatives are documented.
// https://rayaq.ca/ml-models/activation-functions

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/nn/module.h"

namespace rml::nn {

template <Variable (*kFn)(const Variable&)>
class Activation : public UnaryModule {
 public:
  Variable Forward(const Variable& x) override { return kFn(x); }
};

using Relu = Activation<autograd::Relu>;
using Tanh = Activation<autograd::Tanh>;
using Sigmoid = Activation<autograd::Sigmoid>;
using Gelu = Activation<autograd::Gelu>;
using Silu = Activation<autograd::Silu>;

}  // namespace rml::nn

#endif  // RML_NN_ACTIVATION_H_

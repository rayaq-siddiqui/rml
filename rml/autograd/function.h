#ifndef RML_AUTOGRAD_FUNCTION_H_
#define RML_AUTOGRAD_FUNCTION_H_

// User-defined differentiable operations, like torch.autograd.Function.
// https://rayaq.ca/ml-models/computation-graphs
//
// Subclass Function, compute the value in Forward and the input gradients in
// Backward, keeping whatever Forward needs to hand to Backward as members.
// Apply runs Forward without recording (so its internals cost no graph) and
// records one Node that calls Backward:
//
//   class Cube : public Function {
//    public:
//     Tensor Forward(std::span<const Tensor> in) override {
//       x_ = in[0];
//       return rml::Pow(x_, 3);
//     }
//     std::vector<Tensor> Backward(const Tensor& g) override {
//       return {rml::Mul(g, rml::Mul(rml::Square(x_), 3.0f))};
//     }
//    private:
//     Tensor x_;
//   };
//   Variable y = Apply(std::make_shared<Cube>(), {x});

#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"

namespace rml::autograd {

class Function {
 public:
  virtual ~Function() = default;

  // The Node name shown in grad_fn()->name().
  virtual std::string name() const { return "Function"; }
  virtual Tensor Forward(std::span<const Tensor> inputs) = 0;
  // One gradient per input, each the shape of its input; an undefined Tensor
  // for an input with no gradient. Saved state is released after a Backward
  // without retain_graph.
  virtual std::vector<Tensor> Backward(const Tensor& grad) = 0;
};

Variable Apply(std::shared_ptr<Function> function, std::initializer_list<Variable> inputs);

}  // namespace rml::autograd

#endif  // RML_AUTOGRAD_FUNCTION_H_

#include "rml/autograd/function.h"

#include <initializer_list>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/tensor.h"

namespace rml::autograd {

Variable Apply(std::shared_ptr<Function> function, std::initializer_list<Variable> inputs) {
  RML_CHECK(function != nullptr, "Apply needs a Function");
  std::vector<Tensor> values;
  values.reserve(inputs.size());
  for (const Variable& input : inputs) values.push_back(input.value());
  Tensor out;
  {
    NoGradGuard no_grad;
    out = function->Forward(values);
  }
  std::string name = function->name();
  return MakeResult(std::move(out), std::move(name),
                    std::span<const Variable>(inputs.begin(), inputs.size()),
                    [function = std::move(function)](const Tensor& grad, std::span<const bool>) {
                      return function->Backward(grad);
                    });
}

}  // namespace rml::autograd

#ifndef RML_AUTOGRAD_GRAD_CHECK_H_
#define RML_AUTOGRAD_GRAD_CHECK_H_

// Numerical gradient checking.
// https://rayaq.ca/ml-models/backpropagation
//
// Compares the gradients autograd computes with central differences,
//   dL/dx_i ~ (L(x + eps e_i) - L(x - eps e_i)) / (2 eps),
// whose error shrinks as eps^2. The function under test may return any
// shape; it is reduced to the scalar L = sum(w * f(inputs)) with fixed random
// weights w, so every output element (and any mix-up between them) shows up
// in the gradient.

#include <cstdint>
#include <functional>
#include <span>

#include "rml/autograd/variable.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::autograd {

struct GradCheckOptions {
  float epsilon = 1e-3f;
  // An element passes when |analytic - numeric| <= atol + rtol * |numeric|.
  float atol = 1e-3f;
  float rtol = 1e-2f;
  std::uint32_t seed = 0;
};

using GradCheckFn = std::function<Variable(std::span<const Variable> inputs)>;

// Checks the gradient of `fn` with respect to every input; inputs must be
// f32. Returns the first mismatch as an error naming the input and element.
Status GradCheck(const GradCheckFn& fn, std::span<const Tensor> inputs,
                 const GradCheckOptions& options = {});

}  // namespace rml::autograd

#endif  // RML_AUTOGRAD_GRAD_CHECK_H_

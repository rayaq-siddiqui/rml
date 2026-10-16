#include "rml/autograd/grad_check.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::autograd {
namespace {

// Uniform in [-1, 1), built from raw mt19937 bits because the standard
// distributions differ between standard libraries.
Tensor RandomWeights(const Shape& shape, std::uint32_t seed) {
  std::mt19937 gen(seed);
  Tensor w = Tensor::Empty(shape);
  float* data = w.data<float>();
  for (std::int64_t i = 0; i < w.numel(); ++i) {
    data[i] = static_cast<float>(gen() >> 8) * 0x1p-23f - 1.0f;
  }
  return w;
}

double WeightedSum(const Tensor& out, const Tensor& weights) {
  const Tensor y = out.Contiguous();
  const float* py = y.data<float>();
  const float* pw = weights.data<float>();
  double sum = 0;
  for (std::int64_t i = 0; i < y.numel(); ++i) sum += static_cast<double>(py[i]) * pw[i];
  return sum;
}

}  // namespace

Status GradCheckVariables(const std::function<Variable()>& fn, std::span<const Variable> vars,
                          const GradCheckOptions& options) {
  for (Variable v : vars) {
    RML_CHECK(v.value().dtype() == DType::kF32, "GradCheck needs f32 inputs");
    RML_CHECK(v.is_leaf() && v.requires_grad(), "GradCheck needs leaves that require grad");
    v.ZeroGrad();
  }

  const Variable out = fn();
  if (!out.requires_grad()) {
    return Status(StatusCode::kInvalidArgument, "the function's output does not require grad");
  }
  const Tensor weights = RandomWeights(out.shape(), options.seed);
  SumAll(Mul(out, Variable(weights))).Backward();

  NoGradGuard no_grad;
  for (std::size_t i = 0; i < vars.size(); ++i) {
    const Tensor& grad = vars[i].grad();
    float* x = vars[i].value().data<float>();
    for (std::int64_t j = 0; j < vars[i].numel(); ++j) {
      const float saved = x[j];
      x[j] = saved + options.epsilon;
      const double plus = WeightedSum(fn().value(), weights);
      x[j] = saved - options.epsilon;
      const double minus = WeightedSum(fn().value(), weights);
      x[j] = saved;
      const double numeric = (plus - minus) / (2.0 * options.epsilon);
      const double analytic = grad.defined() ? grad.data<float>()[j] : 0.0;
      if (!(std::abs(analytic - numeric) <= options.atol + options.rtol * std::abs(numeric))) {
        return Status(StatusCode::kInternal, "gradient mismatch at input " + std::to_string(i) +
                                                 ", element " + std::to_string(j) + ": analytic " +
                                                 std::to_string(analytic) + ", numeric " +
                                                 std::to_string(numeric));
      }
    }
  }
  return OkStatus();
}

Status GradCheck(const GradCheckFn& fn, std::span<const Tensor> inputs,
                 const GradCheckOptions& options) {
  std::vector<Variable> vars;
  for (const Tensor& input : inputs) {
    RML_CHECK(input.dtype() == DType::kF32, "GradCheck needs f32 inputs");
    vars.emplace_back(input.Clone(), /*requires_grad=*/true);
  }
  return GradCheckVariables([&] { return fn(vars); }, vars, options);
}

}  // namespace rml::autograd

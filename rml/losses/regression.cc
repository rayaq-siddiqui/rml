#include "rml/losses/regression.h"

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/tensor.h"
#include "rml/losses/reduction.h"

namespace rml::losses {
namespace {

Variable Residual(const Variable& prediction, const Tensor& target) {
  RML_CHECK(prediction.shape() == target.shape(), "prediction " + prediction.shape().ToString() +
                                                      " and target " + target.shape().ToString() +
                                                      " differ in shape");
  return prediction - Variable(target);
}

}  // namespace

Variable MseLoss(const Variable& prediction, const Tensor& target, Reduction reduction) {
  return Reduce(autograd::Square(Residual(prediction, target)), reduction);
}

Variable MaeLoss(const Variable& prediction, const Tensor& target, Reduction reduction) {
  return Reduce(autograd::Abs(Residual(prediction, target)), reduction);
}

Variable HuberLoss(const Variable& prediction, const Tensor& target, float delta,
                   Reduction reduction) {
  RML_CHECK(delta > 0, "Huber delta must be positive");
  const Variable error = autograd::Abs(Residual(prediction, target));
  // quadratic = min(|r|, delta): 0.5 q^2 covers the inner region and
  // delta (|r| - q) adds the linear tail outside it.
  const Variable quadratic = autograd::Clamp(error, 0, delta);
  return Reduce(0.5f * autograd::Square(quadratic) + delta * (error - quadratic), reduction);
}

}  // namespace rml::losses

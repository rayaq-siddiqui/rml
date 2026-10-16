#ifndef RML_LOSSES_REGRESSION_H_
#define RML_LOSSES_REGRESSION_H_

// Losses for real-valued targets. Each compares `prediction` with a target of
// the same shape and treats the target as a constant.
// https://rayaq.ca/ml-models/loss-functions

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"
#include "rml/losses/reduction.h"

namespace rml::losses {

// (p - y)^2. The maximum-likelihood loss under Gaussian noise; large errors
// dominate it.
Variable MseLoss(const Variable& prediction, const Tensor& target,
                 Reduction reduction = Reduction::kMean);

// |p - y|. Gaussian -> Laplace noise: robust to outliers, and its minimizer is
// the median rather than the mean.
Variable MaeLoss(const Variable& prediction, const Tensor& target,
                 Reduction reduction = Reduction::kMean);

// Quadratic for |p - y| <= delta and linear beyond it, joined so the value and
// slope are continuous: MSE's smoothness near zero, MAE's robustness far out.
Variable HuberLoss(const Variable& prediction, const Tensor& target, float delta = 1,
                   Reduction reduction = Reduction::kMean);

}  // namespace rml::losses

#endif  // RML_LOSSES_REGRESSION_H_

#include "rml/losses/variational.h"

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/losses/reduction.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::losses {
namespace {

void CheckSameShape(const Variable& mean, const Variable& log_var) {
  RML_CHECK(mean.shape() == log_var.shape(), "mean " + mean.shape().ToString() +
                                                 " and log variance " + log_var.shape().ToString() +
                                                 " differ in shape");
}

}  // namespace

Variable GaussianKlToStandardNormal(const Variable& mean, const Variable& log_var,
                                    Reduction reduction) {
  CheckSameShape(mean, log_var);
  return Reduce(0.5f * (autograd::Exp(log_var) + autograd::Square(mean) - 1.0f - log_var),
                reduction);
}

Variable ReparameterizedSample(const Variable& mean, const Variable& log_var,
                               random::Generator& gen) {
  CheckSameShape(mean, log_var);
  const Variable eps(random::Normal(mean.shape(), gen));
  return mean + autograd::Exp(0.5f * log_var) * eps;
}

}  // namespace rml::losses

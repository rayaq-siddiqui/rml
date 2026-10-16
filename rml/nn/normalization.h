#ifndef RML_NN_NORMALIZATION_H_
#define RML_NN_NORMALIZATION_H_

// Normalization over the last (feature) axis, the kind used in Transformers.
// Rescaling each token's features to a fixed scale keeps activations in a
// range where the next layer's gradients are well behaved, whatever the
// residual stream has accumulated.
// https://rayaq.ca/ml-models/layernorm-and-residuals

#include <cstdint>

#include "rml/autograd/variable.h"
#include "rml/nn/module.h"

namespace rml::nn {

// y = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias, with the biased
// variance (divide by n), as in Ba et al. (2016).
class LayerNorm : public UnaryModule {
 public:
  explicit LayerNorm(std::int64_t dim, float eps = 1e-5f, bool affine = true);
  Variable Forward(const Variable& x) override;

  const Variable& weight() const { return weight_; }
  const Variable& bias() const { return bias_; }

 private:
  std::int64_t dim_;
  float eps_;
  Variable weight_;
  Variable bias_;
};

// y = x / sqrt(mean(x^2) + eps) * weight (Zhang & Sennrich, 2019): LayerNorm
// without centring or bias. Cheaper, and what Llama-family models use.
class RMSNorm : public UnaryModule {
 public:
  explicit RMSNorm(std::int64_t dim, float eps = 1e-6f);
  Variable Forward(const Variable& x) override;

  const Variable& weight() const { return weight_; }

 private:
  std::int64_t dim_;
  float eps_;
  Variable weight_;
};

}  // namespace rml::nn

#endif  // RML_NN_NORMALIZATION_H_

#include "rml/nn/normalization.h"

#include <cstdint>
#include <string>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::nn {
namespace {

void CheckLastDim(const Variable& x, std::int64_t dim, const char* name) {
  RML_CHECK(x.rank() >= 1 && x.dim(-1) == dim, std::string(name) + " expects last dimension " +
                                                   std::to_string(dim) + ", got shape " +
                                                   x.shape().ToString());
}

}  // namespace

LayerNorm::LayerNorm(std::int64_t dim, float eps, bool affine) : dim_(dim), eps_(eps) {
  if (affine) {
    weight_ = RegisterParameter("weight", Tensor::Full(Shape{dim}, 1));
    bias_ = RegisterParameter("bias", Tensor::Zeros(Shape{dim}));
  }
}

Variable LayerNorm::Forward(const Variable& x) {
  using namespace autograd;  // NOLINT(build/namespaces): reads like the formula.
  CheckLastDim(x, dim_, "LayerNorm");
  const Variable centred = x - Mean(x, -1, /*keep_dim=*/true);
  const Variable var = Mean(Square(centred), -1, /*keep_dim=*/true);
  Variable y = centred * Pow(var + eps_, -0.5f);
  return weight_.defined() ? y * weight_ + bias_ : y;
}

RMSNorm::RMSNorm(std::int64_t dim, float eps)
    : dim_(dim), eps_(eps), weight_(RegisterParameter("weight", Tensor::Full(Shape{dim}, 1))) {}

Variable RMSNorm::Forward(const Variable& x) {
  using namespace autograd;  // NOLINT(build/namespaces)
  CheckLastDim(x, dim_, "RMSNorm");
  const Variable mean_square = Mean(Square(x), -1, /*keep_dim=*/true);
  return x * Pow(mean_square + eps_, -0.5f) * weight_;
}

}  // namespace rml::nn

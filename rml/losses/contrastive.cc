#include "rml/losses/contrastive.h"

#include <cstdint>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/losses/classification.h"
#include "rml/losses/reduction.h"

namespace rml::losses {
namespace {

void CheckPairs(const Variable& a, const Variable& b) {
  RML_CHECK(a.rank() == 2 && a.shape() == b.shape(), "expected two [N, D] embeddings, got " +
                                                         a.shape().ToString() + " and " +
                                                         b.shape().ToString());
}

// The epsilon keeps the norm's gradient finite for a zero vector.
Variable Normalize(const Variable& x) {
  return x * autograd::Pow(autograd::Sum(autograd::Square(x), -1, true) + 1e-12f, -0.5f);
}

}  // namespace

Variable ContrastiveLoss(const Variable& a, const Variable& b, const Tensor& same, float margin,
                         Reduction reduction) {
  CheckPairs(a, b);
  RML_CHECK(same.shape() == Shape{a.dim(0)}, "`same` must have shape [N]");
  const Variable squared = autograd::Sum(autograd::Square(a - b), -1);
  const Variable distance = autograd::Sqrt(squared + 1e-12f);
  const Variable y(same);
  const Variable pull = y * squared;
  const Variable push = (1 - y) * autograd::Square(autograd::Relu(margin - distance));
  return Reduce(pull + push, reduction);
}

Variable InfoNceLoss(const Variable& anchors, const Variable& positives, float temperature) {
  CheckPairs(anchors, positives);
  RML_CHECK(temperature > 0, "temperature must be positive");
  const std::int64_t n = anchors.dim(0);
  const Variable logits =
      autograd::MatMul(Normalize(anchors), autograd::Transpose(Normalize(positives), 0, 1)) *
      (1 / temperature);
  Tensor diagonal = Tensor::Empty(Shape{n}, DType::kI32);
  for (std::int64_t i = 0; i < n; ++i)
    diagonal.data<std::int32_t>()[i] = static_cast<std::int32_t>(i);
  return CrossEntropyWithLogits(logits, diagonal);
}

}  // namespace rml::losses

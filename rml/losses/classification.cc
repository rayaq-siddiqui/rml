#include "rml/losses/classification.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "rml/autograd/function.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/losses/reduction.h"

namespace rml::losses {
namespace {

void CheckSameShape(const Shape& a, const Shape& b, const char* what) {
  RML_CHECK(a == b, std::string(what) + " " + a.ToString() + " and targets " + b.ToString() +
                        " differ in shape");
}

// A hand-written node because composing max, abs and log1p from autograd ops
// gets the gradient wrong at x = 0, where abs has a kink that cancels in the
// true derivative.
class SigmoidCrossEntropy : public autograd::Function {
 public:
  std::string name() const override { return "SigmoidCrossEntropy"; }

  Tensor Forward(std::span<const Tensor> inputs) override {
    x_ = inputs[0].Contiguous();
    y_ = inputs[1].Contiguous();
    Tensor out = Tensor::Empty(x_.shape());
    const float* x = x_.data<float>();
    const float* y = y_.data<float>();
    float* o = out.data<float>();
    for (std::int64_t i = 0; i < x_.numel(); ++i) {
      o[i] = std::max(x[i], 0.0f) - x[i] * y[i] + std::log1p(std::exp(-std::abs(x[i])));
    }
    return out;
  }

  std::vector<Tensor> Backward(const Tensor& grad) override {
    return {rml::Mul(grad, rml::Sub(rml::Sigmoid(x_), y_)), Tensor()};
  }

 private:
  Tensor x_;
  Tensor y_;
};

}  // namespace

Variable BinaryCrossEntropyWithLogits(const Variable& logits, const Tensor& targets,
                                      Reduction reduction) {
  CheckSameShape(logits.shape(), targets.shape(), "logits");
  return Reduce(
      autograd::Apply(std::make_shared<SigmoidCrossEntropy>(), {logits, Variable(targets)}),
      reduction);
}

Variable CrossEntropyWithLogits(const Variable& logits, const Tensor& targets,
                                const CrossEntropyOptions& options) {
  RML_CHECK(logits.rank() >= 1 && targets.dtype() == DType::kI32,
            "CrossEntropyWithLogits needs logits [..., C] and i32 targets");
  const std::vector<std::int64_t> dims(logits.shape().dims().begin(),
                                       logits.shape().dims().end() - 1);
  CheckSameShape(Shape(dims), targets.shape(), "logits without the class axis");
  RML_CHECK(options.label_smoothing >= 0 && options.label_smoothing <= 1,
            "label_smoothing must be in [0, 1]");
  const std::int64_t classes = logits.dim(-1);
  const std::int64_t rows = targets.numel();

  // Gather log p[row, target] from the flattened log-probabilities; ignored
  // rows gather index 0 and are zeroed by the mask.
  const Tensor t = targets.Contiguous();
  Tensor flat_index = Tensor::Empty(Shape{rows}, DType::kI32);
  Tensor keep = Tensor::Empty(targets.shape());
  std::int64_t kept = 0;
  for (std::int64_t r = 0; r < rows; ++r) {
    const std::int32_t target = t.data<std::int32_t>()[r];
    const bool ignored = target == options.ignore_index;
    RML_CHECK(ignored || (target >= 0 && target < classes),
              "target " + std::to_string(target) + " is out of range for " +
                  std::to_string(classes) + " classes");
    flat_index.data<std::int32_t>()[r] =
        ignored ? 0 : static_cast<std::int32_t>(r * classes + target);
    keep.data<float>()[r] = ignored ? 0 : 1;
    kept += ignored ? 0 : 1;
  }

  const Variable log_probs = autograd::LogSoftmax(logits, -1);
  Variable per_row = -autograd::Reshape(
      autograd::IndexSelect(autograd::Reshape(log_probs, Shape{rows * classes}), 0, flat_index),
      targets.shape());
  if (options.label_smoothing > 0) {
    // The cross-entropy against the uniform part is -mean_c log p_c.
    const float eps = options.label_smoothing;
    per_row = (1 - eps) * per_row - eps * autograd::Mean(log_probs, -1);
  }
  per_row = per_row * Variable(keep);
  return Reduce(per_row, options.reduction, static_cast<double>(std::max<std::int64_t>(kept, 1)));
}

Variable HingeLoss(const Variable& scores, const Tensor& targets, Reduction reduction) {
  CheckSameShape(scores.shape(), targets.shape(), "scores");
  return Reduce(autograd::Relu(1 - scores * Variable(targets)), reduction);
}

Variable KlDivLoss(const Variable& log_q, const Tensor& p, Reduction reduction) {
  CheckSameShape(log_q.shape(), p.shape(), "log_q");
  // p log p is a constant; where p = 0 it is 0 by convention, so take log of
  // p clamped away from zero (the product is zero there either way).
  const Tensor p_log_p = rml::Mul(p, rml::Log(rml::Clamp(p, 1e-30f, 1)));
  const Variable per_row =
      autograd::Sum(Variable(p_log_p) - Variable(p) * log_q, -1, /*keep_dim=*/false);
  return Reduce(per_row, reduction);
}

}  // namespace rml::losses

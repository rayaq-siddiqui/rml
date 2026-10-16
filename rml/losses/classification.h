#ifndef RML_LOSSES_CLASSIFICATION_H_
#define RML_LOSSES_CLASSIFICATION_H_

// Losses for class labels and distributions. They take logits (unnormalized
// scores) rather than probabilities, so the log of a softmax or sigmoid is
// computed in a form that cannot overflow or take log(0).
// https://rayaq.ca/ml-models/loss-functions
// https://rayaq.ca/ml-models/entropy-and-kl

#include <cstdint>

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"
#include "rml/losses/reduction.h"

namespace rml::losses {

// -[y log sigmoid(x) + (1 - y) log(1 - sigmoid(x))] per element, for targets
// y in [0, 1] shaped like `logits`. Computed as
// max(x, 0) - x y + log(1 + exp(-|x|)), with gradient sigmoid(x) - y.
Variable BinaryCrossEntropyWithLogits(const Variable& logits, const Tensor& targets,
                                      Reduction reduction = Reduction::kMean);

struct CrossEntropyOptions {
  // Rows whose target equals this contribute nothing, and kMean averages over
  // the remaining rows only (padding tokens in language modelling).
  std::int32_t ignore_index = -100;
  // Trains against (1 - eps) one_hot(target) + eps / C instead of the one-hot
  // target, which stops the logits growing without bound.
  float label_smoothing = 0;
  Reduction reduction = Reduction::kMean;
};

// -log softmax(logits)[target] for logits [..., C] and i32 targets [...]
// (the logits' shape without the class axis). kNone returns shape [...].
Variable CrossEntropyWithLogits(const Variable& logits, const Tensor& targets,
                                const CrossEntropyOptions& options = {});

// max(0, 1 - y s) for scores s and targets y in {-1, +1}: zero once an example
// is classified with margin 1, as in a linear SVM.
Variable HingeLoss(const Variable& scores, const Tensor& targets,
                   Reduction reduction = Reduction::kMean);

// KL(p || q) = sum_c p_c (log p_c - log q_c) along the last axis, with q given
// as log-probabilities and p as probabilities (0 log 0 = 0). kMean averages
// over the rows, so the result is a proper per-example divergence.
Variable KlDivLoss(const Variable& log_q, const Tensor& p, Reduction reduction = Reduction::kMean);

}  // namespace rml::losses

#endif  // RML_LOSSES_CLASSIFICATION_H_

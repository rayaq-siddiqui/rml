#ifndef RML_LOSSES_CONTRASTIVE_H_
#define RML_LOSSES_CONTRASTIVE_H_

// Losses on pairs of embeddings: pull matching pairs together and push other
// pairs apart.
// https://rayaq.ca/ml-models/loss-functions

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"
#include "rml/losses/reduction.h"

namespace rml::losses {

// Pairwise margin loss (Hadsell, Chopra and LeCun, 2006) for a, b [N, D] and
// f32 labels `same` [N] in {0, 1}, with d = ||a - b||:
//   same:      d^2
//   different: max(0, margin - d)^2
// Dissimilar pairs farther apart than `margin` cost nothing.
Variable ContrastiveLoss(const Variable& a, const Variable& b, const Tensor& same, float margin = 1,
                         Reduction reduction = Reduction::kMean);

// InfoNCE (the CLIP / SimCLR objective) for anchors and positives [N, D]:
// row i of each is a matching pair and every other row in the batch is a
// negative. The loss is the cross-entropy of picking i among the cosine
// similarities of anchor i to all positives, divided by `temperature`.
Variable InfoNceLoss(const Variable& anchors, const Variable& positives, float temperature = 0.1f);

}  // namespace rml::losses

#endif  // RML_LOSSES_CONTRASTIVE_H_

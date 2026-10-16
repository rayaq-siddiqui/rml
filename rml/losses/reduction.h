#ifndef RML_LOSSES_REDUCTION_H_
#define RML_LOSSES_REDUCTION_H_

// How a loss turns its per-element values into what it returns.
// https://rayaq.ca/ml-models/loss-functions

#include "rml/autograd/variable.h"

namespace rml::losses {

using autograd::Variable;

enum class Reduction {
  kMean,  // Average over elements; the default, so the scale ignores batch size.
  kSum,
  kNone,  // The per-element losses, unreduced.
};

// Reduces `per_element` as `reduction` says. kMean divides by `count` when it
// is positive (used when some elements are masked out) and by the number of
// elements otherwise.
Variable Reduce(const Variable& per_element, Reduction reduction, double count = 0);

}  // namespace rml::losses

#endif  // RML_LOSSES_REDUCTION_H_

#include "rml/losses/reduction.h"

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"

namespace rml::losses {

Variable Reduce(const Variable& per_element, Reduction reduction, double count) {
  switch (reduction) {
    case Reduction::kNone:
      return per_element;
    case Reduction::kSum:
      return autograd::SumAll(per_element);
    case Reduction::kMean:
      if (count > 0) return autograd::SumAll(per_element) * static_cast<float>(1 / count);
      return autograd::MeanAll(per_element);
  }
  return per_element;
}

}  // namespace rml::losses

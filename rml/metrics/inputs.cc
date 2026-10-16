#include "rml/metrics/inputs.h"

#include <cstdint>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/tensor.h"

namespace rml::metrics::internal {

std::vector<std::int32_t> LabelVector(const Tensor& labels) {
  RML_CHECK(labels.dtype() == DType::kI32, "labels must be i32");
  RML_CHECK(labels.rank() == 1, "labels must be rank 1");
  const Tensor c = labels.Contiguous();
  const std::int32_t* p = c.data<std::int32_t>();
  return {p, p + c.numel()};
}

std::vector<double> ValueVector(const Tensor& values) {
  RML_CHECK(values.dtype() == DType::kF32, "metric values must be f32");
  const Tensor c = values.Contiguous();
  const float* p = c.data<float>();
  return {p, p + c.numel()};
}

std::vector<bool> BinaryLabelVector(const Tensor& labels) {
  std::vector<bool> result;
  for (std::int32_t label : LabelVector(labels)) {
    RML_CHECK(label == 0 || label == 1, "binary labels must be 0 or 1");
    result.push_back(label == 1);
  }
  return result;
}

}  // namespace rml::metrics::internal

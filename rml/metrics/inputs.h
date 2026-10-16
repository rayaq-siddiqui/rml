#ifndef RML_METRICS_INPUTS_H_
#define RML_METRICS_INPUTS_H_

// Copies metric inputs out of tensors into flat vectors, checking their types.

#include <cstdint>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::metrics::internal {

// RML_CHECKs that `labels` is a rank-1 i32 tensor.
std::vector<std::int32_t> LabelVector(const Tensor& labels);
// Every element of an f32 tensor of any shape, in row-major order, as double.
std::vector<double> ValueVector(const Tensor& values);
// RML_CHECKs that `labels` holds only 0 and 1 and returns them as bools.
std::vector<bool> BinaryLabelVector(const Tensor& labels);

}  // namespace rml::metrics::internal

#endif  // RML_METRICS_INPUTS_H_

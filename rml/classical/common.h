#ifndef RML_CLASSICAL_COMMON_H_
#define RML_CLASSICAL_COMMON_H_

// Input checks and conversions shared by the classical models.

#include <cstdint>
#include <vector>

#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::classical::internal {

// RML_CHECKs that `x` is an f32 [n, d] matrix with n > 0, and copies it.
linalg::Matrix Features(const Tensor& x);
// RML_CHECKs that `x` has `num_features` columns, then copies it.
linalg::Matrix Features(const Tensor& x, std::int64_t num_features);
// RML_CHECKs that `y` is rank-1 f32 of length n.
std::vector<double> Targets(const Tensor& y, std::int64_t n);
// RML_CHECKs that `y` is rank-1 i32 of length n with labels >= 0.
std::vector<std::int32_t> ClassLabels(const Tensor& y, std::int64_t n);
// 1 + the largest label.
int NumClasses(const std::vector<std::int32_t>& labels);

// f32 [n] from doubles, and i32 [n] from ints.
Tensor VectorTensor(const std::vector<double>& values);
Tensor LabelTensor(const std::vector<std::int32_t>& labels);
// The index of the largest entry of each row, as i32 [rows].
Tensor ArgMaxRows(const linalg::Matrix& m);

}  // namespace rml::classical::internal

#endif  // RML_CLASSICAL_COMMON_H_

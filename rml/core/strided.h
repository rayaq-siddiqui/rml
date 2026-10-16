#ifndef RML_CORE_STRIDED_H_
#define RML_CORE_STRIDED_H_

// Iteration over the elements of one or more strided tensors of the same
// shape. The innermost axis is handed to the callback as a whole row so the
// per-element work stays a tight loop the compiler can vectorize.

#include <array>
#include <cstddef>
#include <cstdint>

#include "rml/core/shape.h"

namespace rml::internal {

// Calls fn(offsets, n, inner_strides) once per row of the innermost axis,
// where offsets[k] is the element offset of the row start in operand k and
// inner_strides[k] is operand k's stride along that axis. A rank-0 shape is a
// single row of one element; a shape with no elements produces no calls.
template <std::size_t N, class Fn>
void ForEachRow(const Shape& shape, const std::array<Strides, N>& strides, Fn&& fn) {
  using Offsets = std::array<std::int64_t, N>;
  if (shape.NumElements() == 0) return;
  const int rank = shape.rank();
  if (rank == 0) {
    fn(Offsets{}, std::int64_t{1}, Offsets{});
    return;
  }
  const int inner = rank - 1;
  Offsets inner_strides{};
  for (std::size_t k = 0; k < N; ++k) inner_strides[k] = strides[k][inner];

  std::array<std::int64_t, Shape::kMaxRank> index{};
  Offsets offsets{};
  while (true) {
    fn(offsets, shape[inner], inner_strides);
    // Odometer increment over the outer axes.
    int axis = inner - 1;
    for (; axis >= 0; --axis) {
      const auto a = static_cast<std::size_t>(axis);
      ++index[a];
      for (std::size_t k = 0; k < N; ++k) offsets[k] += strides[k][axis];
      if (index[a] < shape[axis]) break;
      for (std::size_t k = 0; k < N; ++k) offsets[k] -= strides[k][axis] * shape[axis];
      index[a] = 0;
    }
    if (axis < 0) return;
  }
}

}  // namespace rml::internal

#endif  // RML_CORE_STRIDED_H_

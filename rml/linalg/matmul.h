#ifndef RML_LINALG_MATMUL_H_
#define RML_LINALG_MATMUL_H_

// Matrix products on f32 tensors with NumPy `matmul` semantics.
// https://rayaq.ca/ml-models/matrix-multiplication
// https://rayaq.ca/ml-models/vectors-and-dot-products
//
// The last two axes are the matrix axes; all leading axes are batch axes and
// broadcast like elementwise ops. A 1-D left operand acts as a row vector and
// a 1-D right operand as a column vector; the added axis is removed from the
// result. Inputs may be any strided views (a Transpose costs no copy).

#include "rml/core/tensor.h"
#include "rml/linalg/gemm.h"

namespace rml::linalg {

// Inner product of two 1-D tensors of equal length, as a rank-0 tensor.
Tensor Dot(const Tensor& a, const Tensor& b);

// Uses the threaded, cache-blocked Gemm.
Tensor MatMul(const Tensor& a, const Tensor& b);

// a [..., m, k] times a weight already packed for Gemm ([k, n]), as one
// product over all of a's rows: the result is [..., m, n]. a must be f32 of
// rank >= 2.
Tensor MatMulPacked(const Tensor& a, const PackedB& b);

// Same result through the scalar GemmRef (double accumulation); the ground
// truth that faster paths are tested against.
Tensor MatMulRef(const Tensor& a, const Tensor& b);

}  // namespace rml::linalg

#endif  // RML_LINALG_MATMUL_H_

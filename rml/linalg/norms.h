#ifndef RML_LINALG_NORMS_H_
#define RML_LINALG_NORMS_H_

// Vector and matrix norms, condition number, rank and pseudo-inverse.
// https://rayaq.ca/ml-models/matrix-decompositions
//
// A norm measures size. The induced matrix norms measure the most a matrix
// can stretch a vector: ||A||_1 is the largest column sum of |a_ij|,
// ||A||_inf the largest row sum, and the spectral norm ||A||_2 the largest
// singular value. The condition number s_max / s_min of a square matrix
// bounds how much relative error in b can grow in the solution of A x = b;
// it is infinite for a singular matrix.

#include <cstdint>

#include "rml/core/tensor.h"

namespace rml::linalg {

// (sum |x_i|^p)^(1/p) over every element, for p >= 1; p = infinity gives
// max |x_i|. Accumulates in double.
float VectorNorm(const Tensor& x, double p = 2);

enum class MatrixNormKind {
  kFrobenius,  // sqrt(sum a_ij^2)
  kOne,        // max column sum of |a_ij|
  kInf,        // max row sum of |a_ij|
  kSpectral,   // largest singular value
  kNuclear,    // sum of singular values
};
// RML_CHECKs that `a` is an f32 matrix.
float MatrixNorm(const Tensor& a, MatrixNormKind kind = MatrixNormKind::kFrobenius);

// s_max / s_min in the spectral norm; infinity when s_min is zero.
float ConditionNumber(const Tensor& a);

// The number of singular values above `tolerance`. A negative tolerance means
// the NumPy default s_max * max(m, n) * epsilon(f32).
std::int64_t MatrixRank(const Tensor& a, double tolerance = -1);

// The Moore-Penrose pseudo-inverse V diag(1/s) U^T, treating singular values at
// or below the MatrixRank default tolerance as zero. pinv(A) b is the
// minimum-norm least-squares solution of A x = b, for any shape and rank.
Tensor PseudoInverse(const Tensor& a);

}  // namespace rml::linalg

#endif  // RML_LINALG_NORMS_H_

#ifndef RML_LINALG_SVD_H_
#define RML_LINALG_SVD_H_

// Singular value decomposition by one-sided Jacobi rotations.
// https://rayaq.ca/ml-models/linear-algebra-toolkit
//
// Every m x n matrix factors as A = U diag(s) V^T, with U and V having
// orthonormal columns and s >= 0 sorted descending: A rotates (V^T),
// stretches along the axes (s), and rotates again (U). One-sided Jacobi
// (Hestenes) orthogonalizes the columns of A directly: rotating columns p and
// q by the angle that makes them orthogonal is a Jacobi step on A^T A without
// ever forming A^T A, so no precision is lost to squaring. When all columns
// are mutually orthogonal, their norms are the singular values, the
// normalized columns are U, and the accumulated rotations are V.

#include <vector>

#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::linalg {

// The reduced SVD with k = min(m, n): u is m x k, s has k values descending,
// v is n x k. Each pair is signed so v's largest-magnitude entry is positive.
struct SvdFactors {
  Matrix u;
  std::vector<double> s;
  Matrix v;
};
SvdFactors SvdFactor(const Matrix& a);

struct Svd {
  Tensor u;   // [m, k]
  Tensor s;   // [k]
  Tensor vt;  // [k, n]
};
// RML_CHECKs that `a` is an f32 matrix.
Svd SvdDecompose(const Tensor& a);

// Singular values only, descending.
Tensor SingularValues(const Tensor& a);

}  // namespace rml::linalg

#endif  // RML_LINALG_SVD_H_

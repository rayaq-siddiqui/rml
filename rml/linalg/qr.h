#ifndef RML_LINALG_QR_H_
#define RML_LINALG_QR_H_

// QR decomposition by Householder reflections, and least squares.
// https://rayaq.ca/ml-models/matrix-decompositions
//
// A = Q R with Q's columns orthonormal and R upper triangular. Column j of R
// is made by one Householder reflection H = I - 2 v v^T, the mirror that
// sends the rest of column j onto the first axis while leaving earlier
// columns alone. Reflections are orthogonal, so they never amplify rounding
// error; that is why QR, rather than the normal equations A^T A x = A^T b
// (which square the condition number), is the textbook way to fit least
// squares.

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::linalg {

// The reduced factorization of an m x n matrix with k = min(m, n): q is
// m x k with orthonormal columns, r is k x n upper triangular with a
// non-negative diagonal (which makes it unique when A has full rank).
struct QrFactors {
  Matrix q;
  Matrix r;
};
QrFactors QrFactor(const Matrix& a);

struct Qr {
  Tensor q;
  Tensor r;
};
// RML_CHECKs that `a` is an f32 matrix.
Qr QrDecompose(const Tensor& a);

// The x minimizing ||a x - b||_2 for an m x n `a` with m >= n and full column
// rank, by QR; b is [m] or [m, k] and x is [n] or [n, k]. InvalidArgument when
// `a` is rank deficient or wider than tall.
Expected<Tensor> LeastSquares(const Tensor& a, const Tensor& b);

}  // namespace rml::linalg

#endif  // RML_LINALG_QR_H_

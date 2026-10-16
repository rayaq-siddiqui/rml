#ifndef RML_LINALG_CHOLESKY_H_
#define RML_LINALG_CHOLESKY_H_

// Cholesky decomposition of a symmetric positive definite matrix.
// https://rayaq.ca/ml-models/matrix-decompositions
//
// Every symmetric positive definite A factors uniquely as A = L L^T with L
// lower triangular and a positive diagonal: a matrix square root. It costs
// half of LU, needs no pivoting, and fails exactly when A is not positive
// definite, which makes it both the fastest solver for normal equations and
// covariance matrices and the standard test for definiteness. Only the lower
// triangle of A is read; the upper one is assumed to mirror it.

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::linalg {

// L with A = L L^T. InvalidArgument if A is not positive definite.
Expected<Matrix> CholeskyFactor(const Matrix& a);
// Solves L L^T X = B for every column of B, given L from CholeskyFactor.
Matrix CholeskySolve(const Matrix& l, const Matrix& b);

// Tensor versions; RML_CHECK that `a` is a square f32 matrix.
Expected<Tensor> Cholesky(const Tensor& a);
// x with a x = b for b of shape [n] or [n, k]; the result has b's shape.
Expected<Tensor> CholeskySolve(const Tensor& a, const Tensor& b);

}  // namespace rml::linalg

#endif  // RML_LINALG_CHOLESKY_H_

#ifndef RML_LINALG_EIGEN_H_
#define RML_LINALG_EIGEN_H_

// Eigendecomposition of a symmetric matrix by the cyclic Jacobi method.
// https://rayaq.ca/ml-models/linear-algebra-toolkit
//
// A symmetric A has real eigenvalues and an orthonormal basis of
// eigenvectors: A = V diag(w) V^T. Jacobi's method gets there by repeated
// plane rotations: each one picks an off-diagonal pair (p, q) and rotates rows
// and columns p and q by the angle that zeroes a_pq. A rotation can refill
// entries zeroed earlier, but the off-diagonal sum of squares falls with
// every step, and a few sweeps over all pairs drive it to rounding level
// (convergence is quadratic at the end). The product of the rotations is V.
// It is slower than tridiagonal QR for large n but simple, and accurate to
// full relative precision even for tiny eigenvalues.

#include <vector>

#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::linalg {

// Eigenvalues ascending; column i of `vectors` is the unit eigenvector of
// values[i], signed so its largest-magnitude entry is positive.
struct EigenFactors {
  std::vector<double> values;
  Matrix vectors;
};
// Reads only the lower triangle of `a`, which is assumed symmetric.
EigenFactors SymmetricEigenFactor(const Matrix& a);

struct SymmetricEigen {
  Tensor eigenvalues;   // [n]
  Tensor eigenvectors;  // [n, n], one eigenvector per column
};
// RML_CHECKs that `a` is a square f32 matrix.
SymmetricEigen SymmetricEigenDecompose(const Tensor& a);

}  // namespace rml::linalg

#endif  // RML_LINALG_EIGEN_H_

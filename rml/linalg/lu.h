#ifndef RML_LINALG_LU_H_
#define RML_LINALG_LU_H_

// LU decomposition with partial pivoting, and the solves built on it.
// https://rayaq.ca/ml-models/matrix-decompositions
//
// Gaussian elimination factors a square A as P A = L U: L is unit lower
// triangular (the multipliers), U is upper triangular (what elimination leaves
// behind), and P records the row swaps. At each column the row with the
// largest remaining entry becomes the pivot, so no multiplier exceeds 1 in
// magnitude, which keeps elimination stable in practice. Once A is factored,
// solving A x = b costs two triangular solves, O(n^2) per right-hand side, and
// det(A) is the product of U's diagonal with the sign of the permutation.

#include <cstdint>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::linalg {

// The packed factorization: lu holds U on and above the diagonal and L's
// multipliers below it. Row i of P A is row perm[i] of A; sign is det(P).
struct LuFactors {
  Matrix lu;
  std::vector<std::int64_t> perm;
  int sign = 1;
  // True when a pivot was zero to working precision, so A has no inverse.
  bool singular = false;
};

// Factors a square matrix. Always succeeds; check `singular` before solving.
LuFactors LuFactor(Matrix a);
// Solves A X = B for every column of B. InvalidArgument if A is singular.
Expected<Matrix> LuSolve(const LuFactors& factors, const Matrix& b);

// The unpacked factorization of an f32 tensor: perm-permuted A = l u.
struct Lu {
  Tensor l;
  Tensor u;
  std::vector<std::int64_t> perm;
};

// RML_CHECKs that `a` is a square f32 matrix.
Lu LuDecompose(const Tensor& a);
float Determinant(const Tensor& a);
// x with a x = b, where b is a vector [n] or a matrix [n, k]; the result has
// b's shape. InvalidArgument if `a` is singular.
Expected<Tensor> Solve(const Tensor& a, const Tensor& b);
Expected<Tensor> Inverse(const Tensor& a);

}  // namespace rml::linalg

#endif  // RML_LINALG_LU_H_

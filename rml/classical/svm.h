#ifndef RML_CLASSICAL_SVM_H_
#define RML_CLASSICAL_SVM_H_

// A binary soft-margin support vector machine with linear, polynomial and RBF
// kernels.
// https://rayaq.ca/ml-models/support-vector-machines
//
// With labels y_i in {-1, +1} (class 1 is +1) the classifier is
// f(x) = sum_i alpha_i y_i K(x_i, x) + b. Training solves the dual of the
// soft-margin problem,
//   min_alpha 1/2 sum_ij alpha_i alpha_j y_i y_j K(x_i, x_j) - sum_i alpha_i
//   subject to 0 <= alpha_i <= C and sum_i alpha_i y_i = 0,
// which touches the data only through the kernel, so the same solver fits a
// linear margin or one in the RBF kernel's infinite-dimensional feature space.
// The points with alpha_i > 0 are the support vectors: those on or inside the
// margin. C bounds how much any one point can pull, trading margin width
// against training errors (C -> infinity is the hard margin).
//
// The solver is sequential minimal optimization: each step moves the two
// multipliers that most violate the optimality (KKT) conditions, along the
// one direction that keeps sum_i alpha_i y_i fixed, to the exact minimum on
// that line clipped to the box. The pair is chosen as in LIBSVM (Fan, Chen
// and Lin, 2005): the first by the largest gradient violation, the second by
// the largest guaranteed decrease of the objective. It stops when the largest
// violation falls below `tolerance`, the same criterion and default as
// LIBSVM, so results agree with scikit-learn's SVC. The full n x n kernel
// matrix is computed once, which suits a few thousand training points.

#include <cstdint>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::classical {

class SupportVectorClassifier {
 public:
  enum class Kernel {
    kLinear,      // x . z
    kPolynomial,  // (gamma x . z + coef0)^degree
    kRbf,         // exp(-gamma ||x - z||^2)
  };

  struct Options {
    Kernel kernel = Kernel::kRbf;
    double c = 1;
    // 0 means 1 / (d * Var(x)) over all training entries, scikit-learn's
    // gamma="scale".
    double gamma = 0;
    int degree = 3;
    double coef0 = 0;
    double tolerance = 1e-3;
    std::int64_t max_iterations = 10'000'000;
  };

  SupportVectorClassifier() = default;
  explicit SupportVectorClassifier(const Options& options) : options_(options) {}

  // x is f32 [n, d]; y is i32 [n] with labels 0 and 1. Fails when only one
  // class is present, a label is above 1, or SMO hits max_iterations.
  Status Fit(const Tensor& x, const Tensor& y);
  // f32 [n]: f(x), positive for class 1.
  Tensor DecisionFunction(const Tensor& x) const;
  // i32 [n]: 1 where f(x) > 0, else 0.
  Tensor Predict(const Tensor& x) const;

  // Training-row indices of the support vectors, ascending.
  const std::vector<std::int64_t>& support() const { return support_; }
  // f32 [m, d]: the support vectors.
  const Tensor& support_vectors() const { return support_vectors_; }
  // f32 [m]: alpha_i y_i for each support vector.
  const Tensor& dual_coef() const { return dual_coef_; }
  double intercept() const { return intercept_; }
  // The gamma in use, after resolving 0 to its scaled value.
  double gamma() const { return gamma_; }
  std::int64_t iterations() const { return iterations_; }

 private:
  double KernelValue(const double* a, const double* b) const;

  Options options_;
  std::int64_t num_features_ = 0;
  double gamma_ = 0;
  std::vector<std::int64_t> support_;
  Tensor support_vectors_;
  Tensor dual_coef_;
  linalg::Matrix vectors_;
  std::vector<double> coefficients_;
  double intercept_ = 0;
  std::int64_t iterations_ = 0;
};

}  // namespace rml::classical

#endif  // RML_CLASSICAL_SVM_H_

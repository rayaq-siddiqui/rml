#ifndef RML_CLASSICAL_PCA_H_
#define RML_CLASSICAL_PCA_H_

// Principal component analysis.
// https://rayaq.ca/ml-models/pca
//
// PCA finds orthogonal directions of decreasing variance. Centering X and
// taking its SVD, Xc = U diag(s) V^T, gives them directly: the columns of V
// are the principal axes, the variance along axis i is s_i^2 / (n - 1), and
// projecting onto the first c axes is the best rank-c linear reconstruction
// of the data in squared error (Eckart-Young). Using the SVD rather than the
// eigendecomposition of the covariance avoids squaring the condition number.
//
// Each axis is signed so its largest-magnitude entry is positive, which is
// scikit-learn's convention, so components match it entry for entry.

#include <cstdint>

#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::classical {

class Pca {
 public:
  struct Options {
    // Components to keep; -1 keeps min(n, d).
    std::int64_t num_components = -1;
    // Scale projections to unit variance.
    bool whiten = false;
  };

  Pca() = default;
  explicit Pca(const Options& options) : options_(options) {}

  // x is f32 [n, d] with n >= 2. Fails when num_components > min(n, d).
  Status Fit(const Tensor& x);
  // f32 [m, c]: (x - mean) V, divided by sqrt(explained variance) when whitening.
  Tensor Transform(const Tensor& x) const;
  // f32 [m, d]: the reconstruction from projections z [m, c].
  Tensor InverseTransform(const Tensor& z) const;

  const Tensor& components() const { return components_; }                  // f32 [c, d]
  const Tensor& explained_variance() const { return explained_variance_; }  // f32 [c]
  // Share of the total variance on each kept axis.
  const Tensor& explained_variance_ratio() const { return explained_variance_ratio_; }
  const Tensor& singular_values() const { return singular_values_; }  // f32 [c]
  const Tensor& mean() const { return mean_; }                        // f32 [d]

 private:
  Options options_;
  Tensor components_;
  Tensor explained_variance_;
  Tensor explained_variance_ratio_;
  Tensor singular_values_;
  Tensor mean_;
};

}  // namespace rml::classical

#endif  // RML_CLASSICAL_PCA_H_

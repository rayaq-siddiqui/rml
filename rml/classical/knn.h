#ifndef RML_CLASSICAL_KNN_H_
#define RML_CLASSICAL_KNN_H_

// k-nearest neighbors for classification and regression.
// https://rayaq.ca/ml-models/k-nearest-neighbors
//
// Fit only stores the training set; each prediction finds the k training
// points closest to the query in Euclidean distance (by brute force, which is
// exact and simple) and lets them vote, or averages their targets. Equal
// distances are broken by training-row order so results are deterministic.
//
// With distance weighting a neighbor at distance r counts 1 / r. A query that
// coincides with training points uses only those points, since their weight
// is infinite.

#include <cstdint>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::classical {

enum class NeighborWeights { kUniform, kDistance };

struct NeighborsOptions {
  int k = 5;
  NeighborWeights weights = NeighborWeights::kUniform;
};

namespace internal {

struct Neighbor {
  double distance;
  std::int64_t index;
};

// The `k` nearest training rows to `query`, nearest first.
std::vector<Neighbor> NearestNeighbors(const linalg::Matrix& train, const linalg::Matrix& queries,
                                       std::int64_t query, int k);
// Weights for `neighbors`, normalized to sum to 1.
std::vector<double> NeighborWeightsFor(const std::vector<Neighbor>& neighbors,
                                       NeighborWeights weights);

}  // namespace internal

class KNeighborsClassifier {
 public:
  KNeighborsClassifier() = default;
  explicit KNeighborsClassifier(const NeighborsOptions& options) : options_(options) {}

  // x is f32 [n, d], y i32 [n]. Fails when k > n.
  Status Fit(const Tensor& x, const Tensor& y);
  // f32 [m, K]: the weighted share of neighbors in each class.
  Tensor PredictProba(const Tensor& x) const;
  // i32 [m]; ties go to the smallest label.
  Tensor Predict(const Tensor& x) const;

 private:
  NeighborsOptions options_;
  linalg::Matrix train_;
  std::vector<std::int32_t> labels_;
  int num_classes_ = 0;
};

class KNeighborsRegressor {
 public:
  KNeighborsRegressor() = default;
  explicit KNeighborsRegressor(const NeighborsOptions& options) : options_(options) {}

  // x is f32 [n, d], y f32 [n]. Fails when k > n.
  Status Fit(const Tensor& x, const Tensor& y);
  // f32 [m]: the weighted mean of the neighbors' targets.
  Tensor Predict(const Tensor& x) const;

 private:
  NeighborsOptions options_;
  linalg::Matrix train_;
  std::vector<double> targets_;
};

}  // namespace rml::classical

#endif  // RML_CLASSICAL_KNN_H_

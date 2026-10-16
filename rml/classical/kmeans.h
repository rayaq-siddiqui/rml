#ifndef RML_CLASSICAL_KMEANS_H_
#define RML_CLASSICAL_KMEANS_H_

// k-means clustering with k-means++ seeding.
// https://rayaq.ca/ml-models/clustering
//
// k-means looks for k centers that minimize the inertia, the summed squared
// distance from each point to its nearest center. Lloyd's algorithm
// alternates two steps that each can only lower the inertia: assign every
// point to its nearest center, then move every center to the mean of its
// points. It stops at a local minimum, so the starting centers matter.
//
// k-means++ (Arthur and Vassilvitskii, 2007) picks the first center uniformly
// and each next one with probability proportional to its squared distance
// from the nearest center chosen so far. That spreads the seeds out and gives
// an expected inertia within O(log k) of the optimum before Lloyd even runs.
// Fit runs `num_init` seeded restarts and keeps the one with least inertia.

#include <cstdint>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"
#include "rml/random/philox.h"

namespace rml::classical {

class KMeans {
 public:
  struct Options {
    int k = 8;
    int num_init = 4;
    int max_iterations = 300;
    // Stop when the centers move by less than this fraction of the data's
    // mean per-feature variance (summed squared shift).
    double tolerance = 1e-4;
    std::uint64_t seed = 0;
  };

  KMeans() = default;
  explicit KMeans(const Options& options) : options_(options) {}

  // x is f32 [n, d]. Fails when k > n.
  Status Fit(const Tensor& x);
  // i32 [m]: the nearest center of each row.
  Tensor Predict(const Tensor& x) const;

  const Tensor& cluster_centers() const { return centers_; }  // f32 [k, d]
  const Tensor& labels() const { return labels_; }            // i32 [n]
  double inertia() const { return inertia_; }
  int iterations() const { return iterations_; }

 private:
  Options options_;
  Tensor centers_;
  Tensor labels_;
  double inertia_ = 0;
  int iterations_ = 0;
};

namespace internal {

// k-means++ seeds: k rows of x.
linalg::Matrix KMeansPlusPlus(const linalg::Matrix& x, int k, random::Generator& gen);

}  // namespace internal

}  // namespace rml::classical

#endif  // RML_CLASSICAL_KMEANS_H_

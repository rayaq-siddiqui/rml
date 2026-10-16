#include "rml/classical/knn.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "rml/classical/common.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/core/thread_pool.h"
#include "rml/linalg/matrix.h"

namespace rml::classical {
namespace internal {

std::vector<Neighbor> NearestNeighbors(const linalg::Matrix& train, const linalg::Matrix& queries,
                                       std::int64_t query, int k) {
  std::vector<Neighbor> all(static_cast<std::size_t>(train.rows()));
  for (std::int64_t i = 0; i < train.rows(); ++i) {
    double squared = 0;
    for (std::int64_t j = 0; j < train.cols(); ++j) {
      const double diff = train(i, j) - queries(query, j);
      squared += diff * diff;
    }
    all[static_cast<std::size_t>(i)] = {squared, i};
  }
  const auto closer = [](const Neighbor& a, const Neighbor& b) {
    return a.distance < b.distance || (a.distance == b.distance && a.index < b.index);
  };
  std::partial_sort(all.begin(), all.begin() + k, all.end(), closer);
  all.resize(static_cast<std::size_t>(k));
  for (Neighbor& n : all) n.distance = std::sqrt(n.distance);
  return all;
}

std::vector<double> NeighborWeightsFor(const std::vector<Neighbor>& neighbors,
                                       NeighborWeights weights) {
  std::vector<double> w(neighbors.size(), 1.0);
  if (weights == NeighborWeights::kDistance) {
    const bool exact = neighbors.front().distance == 0;
    for (std::size_t i = 0; i < neighbors.size(); ++i) {
      const double r = neighbors[i].distance;
      w[i] = exact ? (r == 0 ? 1.0 : 0.0) : 1 / r;
    }
  }
  double total = 0;
  for (double v : w) total += v;
  for (double& v : w) v /= total;
  return w;
}

}  // namespace internal

namespace {

constexpr std::int64_t kQueryGrain = 16;

Status CheckK(int k, std::int64_t n) {
  RML_CHECK(k >= 1, "k must be at least 1");
  if (k > n) return InvalidArgumentError("k is larger than the number of training rows");
  return OkStatus();
}

}  // namespace

Status KNeighborsClassifier::Fit(const Tensor& x, const Tensor& y) {
  linalg::Matrix train = internal::Features(x);
  RML_RETURN_IF_ERROR(CheckK(options_.k, train.rows()));
  labels_ = internal::ClassLabels(y, train.rows());
  num_classes_ = internal::NumClasses(labels_);
  train_ = std::move(train);
  return OkStatus();
}

Tensor KNeighborsClassifier::PredictProba(const Tensor& x) const {
  RML_CHECK(num_classes_ > 0, "PredictProba called before Fit");
  const linalg::Matrix queries = internal::Features(x, train_.cols());
  const std::int64_t m = queries.rows();
  Tensor probs = Tensor::Zeros(Shape{m, num_classes_});
  float* out = probs.data<float>();
  ParallelFor(0, m, kQueryGrain, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t q = begin; q < end; ++q) {
      const auto neighbors = internal::NearestNeighbors(train_, queries, q, options_.k);
      const auto weights = internal::NeighborWeightsFor(neighbors, options_.weights);
      for (std::size_t i = 0; i < neighbors.size(); ++i) {
        const std::int32_t label = labels_[static_cast<std::size_t>(neighbors[i].index)];
        out[q * num_classes_ + label] += static_cast<float>(weights[i]);
      }
    }
  });
  return probs;
}

Tensor KNeighborsClassifier::Predict(const Tensor& x) const {
  return internal::ArgMaxRows(linalg::Matrix::FromTensor(PredictProba(x)));
}

Status KNeighborsRegressor::Fit(const Tensor& x, const Tensor& y) {
  linalg::Matrix train = internal::Features(x);
  RML_RETURN_IF_ERROR(CheckK(options_.k, train.rows()));
  targets_ = internal::Targets(y, train.rows());
  train_ = std::move(train);
  return OkStatus();
}

Tensor KNeighborsRegressor::Predict(const Tensor& x) const {
  RML_CHECK(!targets_.empty(), "Predict called before Fit");
  const linalg::Matrix queries = internal::Features(x, train_.cols());
  std::vector<double> pred(static_cast<std::size_t>(queries.rows()));
  ParallelFor(0, queries.rows(), kQueryGrain, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t q = begin; q < end; ++q) {
      const auto neighbors = internal::NearestNeighbors(train_, queries, q, options_.k);
      const auto weights = internal::NeighborWeightsFor(neighbors, options_.weights);
      double sum = 0;
      for (std::size_t i = 0; i < neighbors.size(); ++i) {
        sum += weights[i] * targets_[static_cast<std::size_t>(neighbors[i].index)];
      }
      pred[static_cast<std::size_t>(q)] = sum;
    }
  });
  return internal::VectorTensor(pred);
}

}  // namespace rml::classical

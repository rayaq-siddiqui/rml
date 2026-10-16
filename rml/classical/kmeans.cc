#include "rml/classical/kmeans.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "rml/classical/common.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"
#include "rml/random/philox.h"

namespace rml::classical {
namespace {

double SquaredDistance(const linalg::Matrix& a, std::int64_t i, const linalg::Matrix& b,
                       std::int64_t j) {
  double sum = 0;
  for (std::int64_t c = 0; c < a.cols(); ++c) {
    const double diff = a(i, c) - b(j, c);
    sum += diff * diff;
  }
  return sum;
}

// Assigns each row to its nearest center (lowest index on ties) and returns
// the inertia.
double Assign(const linalg::Matrix& x, const linalg::Matrix& centers,
              std::vector<std::int32_t>& labels, std::vector<double>& distances) {
  double inertia = 0;
  for (std::int64_t i = 0; i < x.rows(); ++i) {
    double best = std::numeric_limits<double>::infinity();
    std::int32_t arg = 0;
    for (std::int64_t c = 0; c < centers.rows(); ++c) {
      const double dist = SquaredDistance(x, i, centers, c);
      if (dist < best) {
        best = dist;
        arg = static_cast<std::int32_t>(c);
      }
    }
    labels[static_cast<std::size_t>(i)] = arg;
    distances[static_cast<std::size_t>(i)] = best;
    inertia += best;
  }
  return inertia;
}

struct Run {
  linalg::Matrix centers;
  std::vector<std::int32_t> labels;
  double inertia = std::numeric_limits<double>::infinity();
  int iterations = 0;
};

Run Lloyd(const linalg::Matrix& x, linalg::Matrix centers, int max_iterations, double tolerance) {
  const std::int64_t n = x.rows();
  const std::int64_t d = x.cols();
  const std::int64_t k = centers.rows();
  Run run;
  run.labels.resize(static_cast<std::size_t>(n));
  std::vector<double> distances(static_cast<std::size_t>(n));
  std::vector<std::int64_t> counts(static_cast<std::size_t>(k));
  for (run.iterations = 1; run.iterations <= max_iterations; ++run.iterations) {
    Assign(x, centers, run.labels, distances);
    linalg::Matrix next(k, d);
    std::fill(counts.begin(), counts.end(), 0);
    for (std::int64_t i = 0; i < n; ++i) {
      const auto c = run.labels[static_cast<std::size_t>(i)];
      ++counts[static_cast<std::size_t>(c)];
      for (std::int64_t j = 0; j < d; ++j) next(c, j) += x(i, j);
    }
    for (std::int64_t c = 0; c < k; ++c) {
      if (counts[static_cast<std::size_t>(c)] == 0) {
        // An empty cluster restarts at the point worst served by the others.
        const auto far = std::max_element(distances.begin(), distances.end()) - distances.begin();
        for (std::int64_t j = 0; j < d; ++j) next(c, j) = x(far, j);
        distances[static_cast<std::size_t>(far)] = 0;
        continue;
      }
      for (std::int64_t j = 0; j < d; ++j) {
        next(c, j) /= static_cast<double>(counts[static_cast<std::size_t>(c)]);
      }
    }
    double shift = 0;
    for (std::int64_t c = 0; c < k; ++c) shift += SquaredDistance(next, c, centers, c);
    centers = std::move(next);
    if (shift <= tolerance) break;
  }
  run.iterations = std::min(run.iterations, max_iterations);
  run.inertia = Assign(x, centers, run.labels, distances);
  run.centers = std::move(centers);
  return run;
}

}  // namespace

namespace internal {

linalg::Matrix KMeansPlusPlus(const linalg::Matrix& x, int k, random::Generator& gen) {
  const std::int64_t n = x.rows();
  linalg::Matrix centers(k, x.cols());
  const auto copy_row = [&](std::int64_t from, std::int64_t to) {
    for (std::int64_t j = 0; j < x.cols(); ++j) centers(to, j) = x(from, j);
  };
  copy_row(static_cast<std::int64_t>(gen.UniformInt(static_cast<std::uint64_t>(n))), 0);
  std::vector<double> nearest(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) {
    nearest[static_cast<std::size_t>(i)] = SquaredDistance(x, i, centers, 0);
  }
  for (std::int64_t c = 1; c < k; ++c) {
    double total = 0;
    for (double v : nearest) total += v;
    std::int64_t pick = 0;
    if (total > 0) {
      double target = gen.NextDouble() * total;
      // The last point with positive weight absorbs rounding at the top end.
      for (std::int64_t i = 0; i < n; ++i) {
        const double w = nearest[static_cast<std::size_t>(i)];
        if (w <= 0) continue;
        pick = i;
        if (target < w) break;
        target -= w;
      }
    } else {
      // Fewer distinct points than k: any row will do.
      pick = static_cast<std::int64_t>(gen.UniformInt(static_cast<std::uint64_t>(n)));
    }
    copy_row(pick, c);
    for (std::int64_t i = 0; i < n; ++i) {
      double& v = nearest[static_cast<std::size_t>(i)];
      v = std::min(v, SquaredDistance(x, i, centers, c));
    }
  }
  return centers;
}

}  // namespace internal

Status KMeans::Fit(const Tensor& x) {
  RML_CHECK(options_.k >= 1 && options_.num_init >= 1, "k and num_init must be positive");
  const linalg::Matrix data = internal::Features(x);
  const std::int64_t n = data.rows();
  const std::int64_t d = data.cols();
  if (options_.k > n) return InvalidArgumentError("k is larger than the number of rows");

  double mean_variance = 0;
  for (std::int64_t j = 0; j < d; ++j) {
    double mean = 0;
    for (std::int64_t i = 0; i < n; ++i) mean += data(i, j);
    mean /= static_cast<double>(n);
    double var = 0;
    for (std::int64_t i = 0; i < n; ++i) var += (data(i, j) - mean) * (data(i, j) - mean);
    mean_variance += var / static_cast<double>(n);
  }
  mean_variance /= static_cast<double>(d);

  Run best;
  for (int r = 0; r < options_.num_init; ++r) {
    random::Generator gen(options_.seed, static_cast<std::uint64_t>(r));
    Run run = Lloyd(data, internal::KMeansPlusPlus(data, options_.k, gen), options_.max_iterations,
                    options_.tolerance * mean_variance);
    if (run.inertia < best.inertia) best = std::move(run);
  }
  centers_ = best.centers.ToTensor();
  labels_ = internal::LabelTensor(best.labels);
  inertia_ = best.inertia;
  iterations_ = best.iterations;
  return OkStatus();
}

Tensor KMeans::Predict(const Tensor& x) const {
  RML_CHECK(centers_.defined(), "Predict called before Fit");
  const linalg::Matrix data = internal::Features(x, centers_.dim(1));
  std::vector<std::int32_t> labels(static_cast<std::size_t>(data.rows()));
  std::vector<double> distances(labels.size());
  Assign(data, linalg::Matrix::FromTensor(centers_), labels, distances);
  return internal::LabelTensor(labels);
}

}  // namespace rml::classical

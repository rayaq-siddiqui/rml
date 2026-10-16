#include "rml/retrieval/ivf.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "rml/classical/kmeans.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/retrieval/similarity.h"

namespace rml::retrieval {
namespace {

// Cosine rows are stored unit length, so they score as inner products.
Metric ScoringMetric(Metric metric) {
  return metric == Metric::kCosine ? Metric::kInnerProduct : metric;
}

}  // namespace

IvfIndex::IvfIndex(std::int64_t dim, Metric metric, const Options& options)
    : dim_(dim), metric_(metric), options_(options) {
  RML_CHECK(dim > 0, "dim must be positive");
  RML_CHECK(options.num_lists > 0, "num_lists must be positive");
  set_num_probes(options.num_probes);
}

void IvfIndex::set_num_probes(std::int64_t num_probes) {
  RML_CHECK(num_probes > 0 && num_probes <= options_.num_lists,
            "num_probes must be in [1, num_lists]");
  options_.num_probes = num_probes;
}

Status IvfIndex::Train(const Tensor& sample) {
  Expected<std::vector<float>> rows = internal::PrepareRows(sample, dim_, metric_, "sample");
  if (!rows.has_value()) return rows.status();
  const std::int64_t n = static_cast<std::int64_t>(rows->size()) / dim_;
  if (n < options_.num_lists) return InvalidArgumentError("need at least num_lists sample rows");
  classical::KMeans kmeans({.k = static_cast<int>(options_.num_lists),
                            .num_init = 1,
                            .max_iterations = 50,
                            .seed = options_.seed});
  RML_RETURN_IF_ERROR(kmeans.Fit(Tensor::FromValues<float>(Shape{n, dim_}, *rows)));
  const Tensor& centers = kmeans.cluster_centers();
  centroids_.assign(centers.data<float>(), centers.data<float>() + centers.numel());
  lists_.assign(static_cast<std::size_t>(options_.num_lists), {});
  size_ = 0;
  return OkStatus();
}

std::vector<std::int64_t> IvfIndex::NearestLists(const float* query, std::int64_t count) const {
  const auto d = static_cast<std::size_t>(dim_);
  internal::TopK top(count);
  for (std::int64_t c = 0; c < options_.num_lists; ++c) {
    // Centroids are means of unit vectors, not unit length themselves, so
    // inner product ranks them for cosine as well.
    top.Push(c, Similarity(ScoringMetric(metric_), std::span(query, d),
                           std::span(centroids_).subspan(static_cast<std::size_t>(c) * d, d)));
  }
  std::vector<std::int64_t> ids;
  for (const Neighbor& neighbor : top.Take()) ids.push_back(neighbor.id);
  return ids;
}

Status IvfIndex::Add(const Tensor& vectors) {
  if (!trained()) return InvalidArgumentError("Add before Train");
  Expected<std::vector<float>> rows = internal::PrepareRows(vectors, dim_, metric_, "vectors");
  if (!rows.has_value()) return rows.status();
  const auto d = static_cast<std::size_t>(dim_);
  for (std::size_t r = 0; r < rows->size(); r += d) {
    List& list = lists_[static_cast<std::size_t>(NearestLists(rows->data() + r, 1)[0])];
    list.ids.push_back(size_++);
    list.vectors.insert(list.vectors.end(), rows->begin() + static_cast<std::ptrdiff_t>(r),
                        rows->begin() + static_cast<std::ptrdiff_t>(r + d));
  }
  return OkStatus();
}

Expected<SearchResults> IvfIndex::Search(const Tensor& queries, std::int64_t k,
                                         std::int64_t* scanned) const {
  if (!trained()) return InvalidArgumentError("Search before Train");
  if (k <= 0) return InvalidArgumentError("k must be positive");
  Expected<std::vector<float>> rows = internal::PrepareRows(queries, dim_, metric_, "queries");
  if (!rows.has_value()) return rows.status();
  const auto d = static_cast<std::size_t>(dim_);
  std::int64_t total = 0;
  SearchResults results;
  for (std::size_t q = 0; q < rows->size(); q += d) {
    const std::span<const float> query = std::span<const float>(*rows).subspan(q, d);
    internal::TopK top(k);
    for (const std::int64_t l : NearestLists(query.data(), options_.num_probes)) {
      const List& list = lists_[static_cast<std::size_t>(l)];
      for (std::size_t i = 0; i < list.ids.size(); ++i) {
        top.Push(list.ids[i], Similarity(ScoringMetric(metric_), query,
                                         std::span(list.vectors).subspan(i * d, d)));
      }
      total += static_cast<std::int64_t>(list.ids.size());
    }
    results.push_back(top.Take());
  }
  if (scanned != nullptr) *scanned = total;
  return results;
}

std::vector<std::int64_t> IvfIndex::ListSizes() const {
  std::vector<std::int64_t> sizes;
  for (const List& list : lists_) sizes.push_back(static_cast<std::int64_t>(list.ids.size()));
  return sizes;
}

}  // namespace rml::retrieval

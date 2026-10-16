#include "rml/retrieval/similarity.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::retrieval {
namespace {

// Orders by score, then towards the lower id: a < b when a is the better result.
bool Better(const Neighbor& a, const Neighbor& b) {
  return a.score != b.score ? a.score > b.score : a.id < b.id;
}

float Dot(std::span<const float> a, std::span<const float> b) {
  float sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
  return sum;
}

void Normalize(std::span<float> row) {
  const float norm = std::sqrt(Dot(row, row));
  if (norm == 0) return;
  for (float& value : row) value /= norm;
}

}  // namespace

float Similarity(Metric metric, std::span<const float> q, std::span<const float> x) {
  RML_CHECK(q.size() == x.size(), "vectors differ in length");
  switch (metric) {
    case Metric::kInnerProduct:
      return Dot(q, x);
    case Metric::kCosine: {
      const float norms = std::sqrt(Dot(q, q) * Dot(x, x));
      return norms == 0 ? 0 : Dot(q, x) / norms;
    }
    case Metric::kL2: {
      float sum = 0;
      for (std::size_t i = 0; i < q.size(); ++i) sum += (q[i] - x[i]) * (q[i] - x[i]);
      return -sum;
    }
  }
  return 0;
}

namespace internal {

TopK::TopK(std::int64_t k) : k_(static_cast<std::size_t>(k)) {
  RML_CHECK(k > 0, "k must be positive");
}

void TopK::Push(std::int64_t id, float score) {
  const Neighbor candidate{id, score};
  if (heap_.size() < k_) {
    heap_.push_back(candidate);
    std::push_heap(heap_.begin(), heap_.end(), Better);
  } else if (Better(candidate, heap_.front())) {
    std::pop_heap(heap_.begin(), heap_.end(), Better);
    heap_.back() = candidate;
    std::push_heap(heap_.begin(), heap_.end(), Better);
  }
}

std::vector<Neighbor> TopK::Take() {
  std::sort(heap_.begin(), heap_.end(), Better);
  return std::exchange(heap_, {});
}

Expected<std::vector<float>> PrepareRows(const Tensor& t, std::int64_t dim, Metric metric,
                                         const char* what) {
  if (t.dtype() != DType::kF32 || t.rank() != 2 || t.dim(1) != dim) {
    return InvalidArgumentError(std::string(what) + " must be f32 [n, " + std::to_string(dim) +
                                "], got " + t.shape().ToString());
  }
  const Tensor rows = t.Contiguous();
  std::vector<float> out(rows.data<float>(), rows.data<float>() + rows.numel());
  if (metric == Metric::kCosine) {
    for (std::size_t i = 0; i < out.size(); i += static_cast<std::size_t>(dim)) {
      Normalize(std::span(out).subspan(i, static_cast<std::size_t>(dim)));
    }
  }
  return out;
}

}  // namespace internal

FlatIndex::FlatIndex(std::int64_t dim, Metric metric) : dim_(dim), metric_(metric) {
  RML_CHECK(dim > 0, "dim must be positive");
}

Status FlatIndex::Add(const Tensor& vectors) {
  Expected<std::vector<float>> rows = internal::PrepareRows(vectors, dim_, metric_, "vectors");
  if (!rows.has_value()) return rows.status();
  vectors_.insert(vectors_.end(), rows->begin(), rows->end());
  return OkStatus();
}

Expected<SearchResults> FlatIndex::Search(const Tensor& queries, std::int64_t k) const {
  if (k <= 0) return InvalidArgumentError("k must be positive");
  Expected<std::vector<float>> rows = internal::PrepareRows(queries, dim_, metric_, "queries");
  if (!rows.has_value()) return rows.status();
  const auto d = static_cast<std::size_t>(dim_);
  // Cosine rows are already unit length, so it scores as an inner product.
  const Metric scoring = metric_ == Metric::kCosine ? Metric::kInnerProduct : metric_;
  SearchResults results;
  for (std::size_t q = 0; q < rows->size(); q += d) {
    const std::span<const float> query = std::span<const float>(*rows).subspan(q, d);
    internal::TopK top(k);
    for (std::int64_t i = 0; i < size(); ++i) {
      top.Push(i, Similarity(scoring, query,
                             std::span<const float>(vectors_).subspan(
                                 static_cast<std::size_t>(i) * d, d)));
    }
    results.push_back(top.Take());
  }
  return results;
}

}  // namespace rml::retrieval

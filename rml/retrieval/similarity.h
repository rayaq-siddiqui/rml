#ifndef RML_RETRIEVAL_SIMILARITY_H_
#define RML_RETRIEVAL_SIMILARITY_H_

// Exact nearest-neighbour search over embedding vectors.
// https://rayaq.ca/ml-models/similarity-search
//
// Three similarity measures cover most embedding search:
//   inner product   <q, x>, what a model trained with dot-product scores wants;
//   cosine          <q, x> / (|q| |x|), inner product after both are unit
//                   length, so only direction counts;
//   L2              -|q - x|^2, negated so that for every metric a higher
//                   score means more similar.
// FlatIndex compares a query with every stored vector and keeps the k best in
// a size-k heap: O(n d) per query and always exact. It is the baseline the
// approximate indexes in ivf.h are measured against.

#include <cstdint>
#include <span>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::retrieval {

enum class Metric { kInnerProduct, kCosine, kL2 };

struct Neighbor {
  std::int64_t id;
  float score;  // Higher is more similar.

  friend bool operator==(const Neighbor&, const Neighbor&) = default;
};

// The score of `x` for query `q`; the two must be the same length.
float Similarity(Metric metric, std::span<const float> q, std::span<const float> x);

// k-best results for each query, best first.
using SearchResults = std::vector<std::vector<Neighbor>>;

class FlatIndex {
 public:
  FlatIndex(std::int64_t dim, Metric metric);

  // Appends the rows of f32 [n, dim]; their ids continue from size().
  Status Add(const Tensor& vectors);
  // The min(k, size()) best stored vectors for each row of f32 [m, dim],
  // ties broken towards the lower id.
  Expected<SearchResults> Search(const Tensor& queries, std::int64_t k) const;

  std::int64_t dim() const { return dim_; }
  Metric metric() const { return metric_; }
  std::int64_t size() const { return static_cast<std::int64_t>(vectors_.size()) / dim_; }

 private:
  std::int64_t dim_;
  Metric metric_;
  std::vector<float> vectors_;  // Row-major; unit length under kCosine.
};

namespace internal {

// Keeps the k highest-scoring (id, score) pairs seen so far.
class TopK {
 public:
  explicit TopK(std::int64_t k);
  void Push(std::int64_t id, float score);
  // Best first, ties towards the lower id; leaves the heap empty.
  std::vector<Neighbor> Take();

 private:
  std::size_t k_;
  std::vector<Neighbor> heap_;  // A min-heap: the worst kept result on top.
};

// Checks that `t` is f32 [n, dim] and returns its rows contiguously, unit
// length under kCosine (a zero row stays zero).
Expected<std::vector<float>> PrepareRows(const Tensor& t, std::int64_t dim, Metric metric,
                                         const char* what);

}  // namespace internal

}  // namespace rml::retrieval

#endif  // RML_RETRIEVAL_SIMILARITY_H_

#ifndef RML_RETRIEVAL_IVF_H_
#define RML_RETRIEVAL_IVF_H_

// An inverted-file (IVF) index: approximate search that scans a few clusters.
// https://rayaq.ca/ml-models/vector-indexes
//
// Train runs k-means on a sample to place `num_lists` centroids. Add files
// every vector under its nearest centroid, so the stored vectors split into
// that many inverted lists. Search ranks the centroids for the query and
// scans only the `num_probes` best lists, about num_probes / num_lists of the
// data. A true neighbour sitting just across a cluster boundary is missed, so
// recall trades off against speed through num_probes; probing every list
// gives back exact search.
//
// Under kCosine every vector is made unit length first, so the clustering,
// the list assignment and the scan all run on directions.

#include <cstdint>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/retrieval/similarity.h"

namespace rml::retrieval {

class IvfIndex {
 public:
  struct Options {
    std::int64_t num_lists = 16;
    std::int64_t num_probes = 1;
    std::uint64_t seed = 0;
  };

  IvfIndex(std::int64_t dim, Metric metric, const Options& options);

  // Fits the centroids to f32 [n, dim] with n >= num_lists. Drops anything
  // already added.
  Status Train(const Tensor& sample);
  // Appends the rows of f32 [n, dim] with ids continuing from size(); the
  // index must be trained.
  Status Add(const Tensor& vectors);
  // The min(k, scanned) best vectors in the probed lists for each query, best
  // first. `scanned`, when non-null, receives how many stored vectors were
  // scored in total.
  Expected<SearchResults> Search(const Tensor& queries, std::int64_t k,
                                 std::int64_t* scanned = nullptr) const;

  void set_num_probes(std::int64_t num_probes);
  bool trained() const { return !centroids_.empty(); }
  std::int64_t size() const { return size_; }
  // The number of vectors filed under each list.
  std::vector<std::int64_t> ListSizes() const;

 private:
  struct List {
    std::vector<std::int64_t> ids;
    std::vector<float> vectors;  // Row-major.
  };

  // The `count` centroids that best match `query`, best first.
  std::vector<std::int64_t> NearestLists(const float* query, std::int64_t count) const;

  std::int64_t dim_;
  Metric metric_;
  Options options_;
  std::vector<float> centroids_;  // Row-major [num_lists, dim].
  std::vector<List> lists_;
  std::int64_t size_ = 0;
};

}  // namespace rml::retrieval

#endif  // RML_RETRIEVAL_IVF_H_

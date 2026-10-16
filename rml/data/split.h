#ifndef RML_DATA_SPLIT_H_
#define RML_DATA_SPLIT_H_

// Train/test splits and k-fold cross-validation, as index lists.
// https://rayaq.ca/ml-models/data-splits
// https://rayaq.ca/ml-models/cross-validation
//
// Split before fitting anything on the data (scalers included): statistics
// computed over the test rows leak them into training.

#include <cstdint>
#include <vector>

#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::data {

struct Split {
  std::vector<std::int64_t> train;
  std::vector<std::int64_t> test;
};

// Shuffles 0..n-1 and holds out round(n * test_fraction) of them.
Split TrainTestSplit(std::int64_t n, double test_fraction, random::Generator& gen);

// Like TrainTestSplit, but holds out that fraction of each class in the i32
// `labels` [N] separately, so rare classes appear on both sides.
Split StratifiedSplit(const Tensor& labels, double test_fraction, random::Generator& gen);

// k folds over 0..n-1: fold i tests on the i-th contiguous chunk of the order
// (the first n % k chunks are one larger) and trains on the rest. The order is
// shuffled by `gen`, or kept as 0..n-1 when it is null.
std::vector<Split> KFold(std::int64_t n, int k, random::Generator* gen = nullptr);

// k folds whose test chunks each hold roughly 1/k of every class.
std::vector<Split> StratifiedKFold(const Tensor& labels, int k, random::Generator& gen);

}  // namespace rml::data

#endif  // RML_DATA_SPLIT_H_

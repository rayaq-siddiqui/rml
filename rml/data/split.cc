#include "rml/data/split.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::data {
namespace {

void CheckFraction(double test_fraction) {
  RML_CHECK(test_fraction >= 0 && test_fraction <= 1, "test_fraction must be in [0, 1]");
}

// Indices grouped by label, each group shuffled; groups in label order.
std::vector<std::vector<std::int64_t>> ShuffledClasses(const Tensor& labels,
                                                       random::Generator& gen) {
  RML_CHECK(labels.rank() == 1 && labels.dtype() == DType::kI32, "labels must be a 1-D i32 tensor");
  const Tensor lc = labels.Contiguous();
  const std::int32_t* y = lc.data<std::int32_t>();
  std::map<std::int32_t, std::vector<std::int64_t>> by_class;
  for (std::int64_t i = 0; i < lc.numel(); ++i) by_class[y[i]].push_back(i);
  std::vector<std::vector<std::int64_t>> groups;
  for (auto& [label, members] : by_class) {
    const std::vector<std::int64_t> perm =
        random::Permutation(static_cast<std::int64_t>(members.size()), gen);
    std::vector<std::int64_t> shuffled;
    for (std::int64_t p : perm) shuffled.push_back(members[static_cast<std::size_t>(p)]);
    groups.push_back(std::move(shuffled));
  }
  return groups;
}

std::vector<Split> FoldsFromChunks(std::int64_t n,
                                   const std::vector<std::vector<std::int64_t>>& chunks) {
  std::vector<Split> folds(chunks.size());
  std::vector<int> fold_of(static_cast<std::size_t>(n));
  for (std::size_t f = 0; f < chunks.size(); ++f) {
    for (std::int64_t i : chunks[f]) fold_of[static_cast<std::size_t>(i)] = static_cast<int>(f);
  }
  for (std::size_t f = 0; f < chunks.size(); ++f) {
    folds[f].test = chunks[f];
    std::sort(folds[f].test.begin(), folds[f].test.end());
    for (std::int64_t i = 0; i < n; ++i) {
      if (fold_of[static_cast<std::size_t>(i)] != static_cast<int>(f)) folds[f].train.push_back(i);
    }
  }
  return folds;
}

}  // namespace

Split TrainTestSplit(std::int64_t n, double test_fraction, random::Generator& gen) {
  CheckFraction(test_fraction);
  const std::vector<std::int64_t> order = random::Permutation(n, gen);
  const auto n_test =
      static_cast<std::ptrdiff_t>(std::llround(static_cast<double>(n) * test_fraction));
  Split split;
  split.test.assign(order.begin(), order.begin() + n_test);
  split.train.assign(order.begin() + n_test, order.end());
  return split;
}

Split StratifiedSplit(const Tensor& labels, double test_fraction, random::Generator& gen) {
  CheckFraction(test_fraction);
  Split split;
  for (const std::vector<std::int64_t>& members : ShuffledClasses(labels, gen)) {
    const auto n_test = static_cast<std::ptrdiff_t>(
        std::llround(static_cast<double>(members.size()) * test_fraction));
    split.test.insert(split.test.end(), members.begin(), members.begin() + n_test);
    split.train.insert(split.train.end(), members.begin() + n_test, members.end());
  }
  return split;
}

std::vector<Split> KFold(std::int64_t n, int k, random::Generator* gen) {
  RML_CHECK(k >= 2 && k <= n, "KFold needs 2 <= k <= n");
  std::vector<std::int64_t> order;
  if (gen != nullptr) {
    order = random::Permutation(n, *gen);
  } else {
    order.resize(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), std::int64_t{0});
  }
  std::vector<std::vector<std::int64_t>> chunks(static_cast<std::size_t>(k));
  std::int64_t start = 0;
  for (int f = 0; f < k; ++f) {
    const std::int64_t len = n / k + (f < n % k ? 1 : 0);
    chunks[static_cast<std::size_t>(f)].assign(order.begin() + start, order.begin() + start + len);
    start += len;
  }
  return FoldsFromChunks(n, chunks);
}

std::vector<Split> StratifiedKFold(const Tensor& labels, int k, random::Generator& gen) {
  const std::int64_t n = labels.numel();
  RML_CHECK(k >= 2 && k <= n, "StratifiedKFold needs 2 <= k <= n");
  std::vector<std::vector<std::int64_t>> chunks(static_cast<std::size_t>(k));
  // Deal each class round-robin, continuing where the last class stopped so
  // fold sizes stay within one of each other.
  std::size_t next = 0;
  for (const std::vector<std::int64_t>& members : ShuffledClasses(labels, gen)) {
    for (std::int64_t i : members) {
      chunks[next].push_back(i);
      next = (next + 1) % chunks.size();
    }
  }
  return FoldsFromChunks(n, chunks);
}

}  // namespace rml::data

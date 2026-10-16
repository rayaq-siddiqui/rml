#include "rml/retrieval/ivf.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"
#include "rml/retrieval/similarity.h"

namespace rml::retrieval {
namespace {

constexpr std::int64_t kDim = 16;
constexpr std::int64_t kClusters = 32;
constexpr std::int64_t kK = 10;

// n points around kClusters shared, overlapping centers: clustered like real
// embeddings, but with neighbours often across a cluster boundary.
Tensor Clustered(std::int64_t n, std::uint64_t stream) {
  random::Generator center_gen(7);
  const Tensor centers = random::Normal(Shape{kClusters, kDim}, center_gen, 0, 1);
  random::Generator gen(7, stream);
  Tensor points = random::Normal(Shape{n, kDim}, gen);
  for (std::int64_t i = 0; i < n; ++i) {
    const auto c = static_cast<std::int64_t>(gen.UniformInt(kClusters));
    for (std::int64_t j = 0; j < kDim; ++j) {
      points.data<float>()[i * kDim + j] += centers.data<float>()[c * kDim + j];
    }
  }
  return points;
}

double Recall(const SearchResults& got, const SearchResults& exact) {
  std::int64_t hits = 0;
  std::int64_t total = 0;
  for (std::size_t q = 0; q < exact.size(); ++q) {
    std::set<std::int64_t> truth;
    for (const Neighbor& n : exact[q]) truth.insert(n.id);
    for (const Neighbor& n : got[q]) hits += truth.count(n.id);
    total += static_cast<std::int64_t>(exact[q].size());
  }
  return static_cast<double>(hits) / static_cast<double>(total);
}

class IvfIndexTest : public testing::TestWithParam<Metric> {
 protected:
  void SetUp() override {
    ASSERT_TRUE(flat_.Add(data_).ok());
    ASSERT_TRUE(ivf_.Train(data_).ok());
    ASSERT_TRUE(ivf_.Add(data_).ok());
    Expected<SearchResults> exact = flat_.Search(queries_, kK);
    ASSERT_TRUE(exact.has_value());
    exact_ = *std::move(exact);
  }

  const Tensor data_ = Clustered(4096, 1);
  const Tensor queries_ = Clustered(100, 2);
  FlatIndex flat_{kDim, GetParam()};
  IvfIndex ivf_{kDim, GetParam(), {.num_lists = kClusters}};
  SearchResults exact_;
};

TEST_P(IvfIndexTest, FilesEveryVectorOnce) {
  EXPECT_EQ(ivf_.size(), 4096);
  std::int64_t total = 0;
  for (const std::int64_t size : ivf_.ListSizes()) total += size;
  EXPECT_EQ(total, 4096);
}

TEST_P(IvfIndexTest, ProbingEveryListIsExact) {
  ivf_.set_num_probes(kClusters);
  std::int64_t scanned = 0;
  Expected<SearchResults> results = ivf_.Search(queries_, kK, &scanned);
  ASSERT_TRUE(results.has_value());
  EXPECT_EQ(scanned, 100 * 4096);
  for (std::size_t q = 0; q < exact_.size(); ++q) {
    ASSERT_EQ((*results)[q].size(), exact_[q].size());
    for (std::size_t i = 0; i < exact_[q].size(); ++i) {
      EXPECT_EQ((*results)[q][i].id, exact_[q][i].id) << q << " " << i;
      EXPECT_NEAR((*results)[q][i].score, exact_[q][i].score, 1e-4f);
    }
  }
}

TEST_P(IvfIndexTest, RecallGrowsWithProbes) {
  double previous = 0;
  for (const std::int64_t probes : {1, 2, 4, 8}) {
    ivf_.set_num_probes(probes);
    std::int64_t scanned = 0;
    Expected<SearchResults> results = ivf_.Search(queries_, kK, &scanned);
    ASSERT_TRUE(results.has_value());
    const double recall = Recall(*results, exact_);
    EXPECT_GE(recall, previous) << probes;
    previous = recall;
    // The clusters overlap, so one list misses many true neighbours; a few
    // of 32 find nearly all of them while scoring an eighth of the data.
    if (probes == 1) {
      EXPECT_LT(recall, 0.85);
    }
    if (probes == 4) {
      EXPECT_GE(recall, 0.9);
      EXPECT_LT(scanned, 100 * 4096 / 6);
    }
    if (probes == 8) {
      EXPECT_GE(recall, 0.95);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Metrics, IvfIndexTest,
                         testing::Values(Metric::kInnerProduct, Metric::kCosine, Metric::kL2));

TEST(IvfIndexErrorsTest, NeedsTrainingAndEnoughSamples) {
  IvfIndex index(2, Metric::kL2, {.num_lists = 4});
  EXPECT_FALSE(index.trained());
  EXPECT_EQ(index.Add(Tensor::Zeros(Shape{1, 2})).code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(index.Search(Tensor::Zeros(Shape{1, 2}), 1).status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(index.Train(Tensor::Zeros(Shape{3, 2})).code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(index.Train(Tensor::Zeros(Shape{8, 3})).code(), StatusCode::kInvalidArgument);
}

TEST(IvfIndexDeathTest, RejectsBadProbeCounts) {
  IvfIndex index(2, Metric::kL2, {.num_lists = 4});
  EXPECT_DEATH(index.set_num_probes(5), "num_probes");
  EXPECT_DEATH(index.set_num_probes(0), "num_probes");
}

}  // namespace
}  // namespace rml::retrieval

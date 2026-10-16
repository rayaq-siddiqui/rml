#include "rml/retrieval/similarity.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::retrieval {
namespace {

TEST(SimilarityTest, ScoresEachMetric) {
  const std::vector<float> q = {1, 2, 2};
  const std::vector<float> x = {2, 0, 1};
  EXPECT_FLOAT_EQ(Similarity(Metric::kInnerProduct, q, x), 4);
  EXPECT_FLOAT_EQ(Similarity(Metric::kCosine, q, x), 4 / (3 * std::sqrt(5.0f)));
  EXPECT_FLOAT_EQ(Similarity(Metric::kL2, q, x), -(1 + 4 + 1));
  EXPECT_FLOAT_EQ(Similarity(Metric::kCosine, q, std::vector<float>{0, 0, 0}), 0);
}

TEST(SimilarityDeathTest, RejectsDifferentLengths) {
  EXPECT_DEATH(Similarity(Metric::kL2, std::vector<float>{1}, std::vector<float>{1, 2}),
               "differ in length");
}

TEST(TopKTest, KeepsTheBestAndBreaksTiesById) {
  internal::TopK top(3);
  const float scores[] = {0.5f, 2.0f, 1.0f, 2.0f, -1.0f, 1.0f};
  for (std::int64_t i = 0; i < 6; ++i) top.Push(i, scores[i]);
  EXPECT_EQ(top.Take(), (std::vector<Neighbor>{{1, 2.0f}, {3, 2.0f}, {2, 1.0f}}));
}

// The k best by sorting every score: the reference FlatIndex must match.
std::vector<Neighbor> BruteForce(Metric metric, const Tensor& data, const float* query,
                                 std::int64_t k) {
  const std::int64_t d = data.dim(1);
  std::vector<Neighbor> all;
  for (std::int64_t i = 0; i < data.dim(0); ++i) {
    all.push_back(
        {i, Similarity(metric, std::span(query, static_cast<std::size_t>(d)),
                       std::span(data.data<float>() + i * d, static_cast<std::size_t>(d)))});
  }
  std::stable_sort(all.begin(), all.end(),
                   [](const Neighbor& a, const Neighbor& b) { return a.score > b.score; });
  all.resize(static_cast<std::size_t>(std::min<std::int64_t>(k, data.dim(0))));
  return all;
}

class FlatIndexTest : public testing::TestWithParam<Metric> {};

TEST_P(FlatIndexTest, MatchesBruteForce) {
  random::Generator gen(3);
  const Tensor data = random::Normal(Shape{300, 8}, gen);
  const Tensor queries = random::Normal(Shape{20, 8}, gen);
  FlatIndex index(8, GetParam());
  // Added in two parts to check that ids continue.
  ASSERT_TRUE(index.Add(data.Slice(0, 0, 100)).ok());
  ASSERT_TRUE(index.Add(data.Slice(0, 100, 300)).ok());
  EXPECT_EQ(index.size(), 300);
  Expected<SearchResults> results = index.Search(queries, 10);
  ASSERT_TRUE(results.has_value()) << results.status().message();
  ASSERT_EQ(results->size(), 20u);
  for (std::int64_t q = 0; q < 20; ++q) {
    const std::vector<Neighbor> expected =
        BruteForce(GetParam(), data, queries.data<float>() + q * 8, 10);
    const std::vector<Neighbor>& got = (*results)[static_cast<std::size_t>(q)];
    ASSERT_EQ(got.size(), expected.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
      EXPECT_EQ(got[i].id, expected[i].id) << q << " " << i;
      EXPECT_NEAR(got[i].score, expected[i].score, 1e-5f) << q << " " << i;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Metrics, FlatIndexTest,
                         testing::Values(Metric::kInnerProduct, Metric::kCosine, Metric::kL2));

TEST(FlatIndexTest, CosineIgnoresLengthAndInnerProductDoesNot) {
  const Tensor data = Tensor::FromValues(Shape{2, 2}, {1, 0, 10, 10});
  const Tensor query = Tensor::FromValues(Shape{1, 2}, {1, 0.1f});
  FlatIndex cosine(2, Metric::kCosine);
  FlatIndex inner(2, Metric::kInnerProduct);
  ASSERT_TRUE(cosine.Add(data).ok());
  ASSERT_TRUE(inner.Add(data).ok());
  EXPECT_EQ((*cosine.Search(query, 1))[0][0].id, 0);
  EXPECT_EQ((*inner.Search(query, 1))[0][0].id, 1);
}

TEST(FlatIndexTest, ReturnsAtMostSizeResults) {
  FlatIndex index(2, Metric::kL2);
  EXPECT_TRUE((*index.Search(Tensor::Zeros(Shape{1, 2}), 5))[0].empty());
  ASSERT_TRUE(index.Add(Tensor::FromValues(Shape{2, 2}, {0, 0, 3, 4})).ok());
  EXPECT_EQ((*index.Search(Tensor::Zeros(Shape{1, 2}), 5))[0],
            (std::vector<Neighbor>{{0, 0.0f}, {1, -25.0f}}));
}

TEST(FlatIndexTest, RejectsBadInputs) {
  FlatIndex index(3, Metric::kL2);
  EXPECT_EQ(index.Add(Tensor::Zeros(Shape{2, 4})).code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(index.Add(Tensor::Zeros(Shape{3})).code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(index.Search(Tensor::Zeros(Shape{1, 2}), 1).status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(index.Search(Tensor::Zeros(Shape{1, 3}), 0).status().code(),
            StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::retrieval

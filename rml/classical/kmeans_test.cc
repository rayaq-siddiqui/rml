#include "rml/classical/kmeans.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"
#include "rml/random/philox.h"

namespace rml::classical {
namespace {

// 50 points around each of (0, 0), (10, 0) and (0, 10).
Tensor ThreeBlobs(std::uint64_t seed) {
  random::Generator gen(seed);
  const float centers[3][2] = {{0, 0}, {10, 0}, {0, 10}};
  Tensor x = Tensor::Empty(Shape{150, 2});
  for (std::int64_t i = 0; i < 150; ++i) {
    x.data<float>()[2 * i] = centers[i / 50][0] + 0.5f * gen.NextNormal();
    x.data<float>()[2 * i + 1] = centers[i / 50][1] + 0.5f * gen.NextNormal();
  }
  return x;
}

TEST(KMeansTest, RecoversSeparatedBlobs) {
  const Tensor x = ThreeBlobs(1);
  KMeans::Options options;
  options.k = 3;
  KMeans model(options);
  ASSERT_TRUE(model.Fit(x).ok());
  // Every blob lands in one cluster, and the three clusters differ.
  std::set<std::int32_t> seen;
  for (std::int64_t blob = 0; blob < 3; ++blob) {
    const std::int32_t label = model.labels().data<std::int32_t>()[blob * 50];
    for (std::int64_t i = blob * 50; i < blob * 50 + 50; ++i) {
      EXPECT_EQ(model.labels().data<std::int32_t>()[i], label);
    }
    seen.insert(label);
    const float* c = model.cluster_centers().data<float>() + 2 * label;
    const float want[3][2] = {{0, 0}, {10, 0}, {0, 10}};
    EXPECT_NEAR(c[0], want[blob][0], 0.3);
    EXPECT_NEAR(c[1], want[blob][1], 0.3);
  }
  EXPECT_EQ(seen.size(), 3u);
  // Inertia is ~150 points x 2 dims x 0.25 variance.
  EXPECT_NEAR(model.inertia(), 75, 20);
  EXPECT_TRUE(std::equal(model.labels().data<std::int32_t>(),
                         model.labels().data<std::int32_t>() + 150,
                         model.Predict(x).data<std::int32_t>()));
}

TEST(KMeansTest, InertiaMatchesHandComputation) {
  // Two obvious pairs: centers 0.5 and 10.5, each point 0.5 away.
  const Tensor x = Tensor::FromValues(Shape{4, 1}, {0, 1, 10, 11});
  KMeans::Options options;
  options.k = 2;
  KMeans model(options);
  ASSERT_TRUE(model.Fit(x).ok());
  EXPECT_NEAR(model.inertia(), 4 * 0.25, 1e-9);
  const float* c = model.cluster_centers().data<float>();
  EXPECT_NEAR(std::min(c[0], c[1]), 0.5, 1e-6);
  EXPECT_NEAR(std::max(c[0], c[1]), 10.5, 1e-6);
}

TEST(KMeansTest, SameSeedSameResult) {
  const Tensor x = ThreeBlobs(2);
  KMeans::Options options;
  options.k = 5;
  options.seed = 7;
  KMeans a(options);
  KMeans b(options);
  ASSERT_TRUE(a.Fit(x).ok());
  ASSERT_TRUE(b.Fit(x).ok());
  EXPECT_EQ(a.inertia(), b.inertia());
  EXPECT_TRUE(std::equal(a.cluster_centers().data<float>(), a.cluster_centers().data<float>() + 10,
                         b.cluster_centers().data<float>()));
}

TEST(KMeansTest, PlusPlusSeedsAreDistinctRows) {
  const linalg::Matrix x = linalg::Matrix::FromTensor(ThreeBlobs(3));
  random::Generator gen(4);
  const linalg::Matrix seeds = internal::KMeansPlusPlus(x, 3, gen);
  // With well-separated blobs, D^2 sampling almost surely takes one per blob.
  std::set<int> blobs;
  for (std::int64_t c = 0; c < 3; ++c) {
    const int blob = seeds(c, 0) > 5 ? 1 : (seeds(c, 1) > 5 ? 2 : 0);
    blobs.insert(blob);
  }
  EXPECT_EQ(blobs.size(), 3u);
}

TEST(KMeansTest, MoreClustersThanDistinctPoints) {
  const Tensor x = Tensor::FromValues(Shape{4, 1}, {1, 1, 1, 2});
  KMeans::Options options;
  options.k = 3;
  KMeans model(options);
  ASSERT_TRUE(model.Fit(x).ok());
  EXPECT_NEAR(model.inertia(), 0, 1e-12);
}

TEST(KMeansTest, TooManyClustersIsAnError) {
  KMeans::Options options;
  options.k = 5;
  KMeans model(options);
  EXPECT_EQ(model.Fit(Tensor::FromValues(Shape{2, 1}, {0, 1})).code(),
            StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::classical

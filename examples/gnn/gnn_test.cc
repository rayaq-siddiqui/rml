#include "examples/gnn/gnn.h"

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::examples {
namespace {

TEST(NormalizedAdjacencyTest, PathGraph) {
  // 0 - 1 - 2: with self loops the degrees are 2, 3 and 2.
  const Tensor a = NormalizedAdjacency(3, {{0, 1}, {1, 2}});
  ASSERT_EQ(a.shape(), (Shape{3, 3}));
  EXPECT_FLOAT_EQ(a.At<float>({0, 0}), 0.5f);
  EXPECT_FLOAT_EQ(a.At<float>({1, 1}), 1.0f / 3);
  EXPECT_FLOAT_EQ(a.At<float>({0, 1}), 1 / std::sqrt(6.0f));
  EXPECT_FLOAT_EQ(a.At<float>({1, 0}), a.At<float>({0, 1}));
  EXPECT_EQ(a.At<float>({0, 2}), 0);
}

TEST(NormalizedAdjacencyTest, RegularGraphAverages) {
  // On a triangle every degree is 3, so each row averages the three nodes.
  const Tensor a = NormalizedAdjacency(3, {{0, 1}, {1, 2}, {0, 2}});
  for (std::int64_t i = 0; i < 3; ++i) {
    for (std::int64_t j = 0; j < 3; ++j) EXPECT_FLOAT_EQ(a.At<float>({i, j}), 1.0f / 3);
  }
}

TEST(NormalizedAdjacencyTest, IsolatedNodeKeepsItself) {
  const Tensor a = NormalizedAdjacency(2, {});
  EXPECT_EQ(a.At<float>({0, 0}), 1);
  EXPECT_EQ(a.At<float>({0, 1}), 0);
}

TEST(StochasticBlockGraphTest, MostEdgesStayInsideAClass) {
  const BlockGraphOptions options;
  const Graph graph = StochasticBlockGraph(options, 0);
  EXPECT_EQ(graph.num_nodes, 400);
  EXPECT_EQ(graph.features.shape(), (Shape{400, 16}));
  EXPECT_EQ(graph.labels.At<std::int32_t>({0}), 0);
  EXPECT_EQ(graph.labels.At<std::int32_t>({399}), 3);
  // Expected within-class edges: 4 * C(100, 2) * 0.05 = 990; across:
  // C(400, 2) - 4 * C(100, 2) = 60000 pairs at 0.004 = 240.
  std::int64_t same = 0;
  for (const auto& [i, j] : graph.edges) {
    EXPECT_LT(i, j);
    same += graph.labels.At<std::int32_t>({i}) == graph.labels.At<std::int32_t>({j});
  }
  EXPECT_NEAR(static_cast<double>(same), 990, 100);
  EXPECT_NEAR(static_cast<double>(graph.edges.size()) - static_cast<double>(same), 240, 50);
  EXPECT_EQ(StochasticBlockGraph(options, 0).edges, graph.edges);
}

TEST(TrainGnnTest, NeighboursFixWhatFeaturesCannot) {
  const GnnResult result = TrainGnn({});
  ASSERT_EQ(result.gcn_loss.size(), 200u);
  EXPECT_LT(result.gcn_loss.back(), result.gcn_loss.front());
  // With 10 labels per class the GCN classifies 96 to 99% of the other nodes
  // across seeds; the MLP, seeing each node's noisy features alone, 64 to 72%.
  EXPECT_GT(result.gcn_test_accuracy, 0.93f);
  EXPECT_LT(result.mlp_test_accuracy, 0.8f);
}

}  // namespace
}  // namespace rml::examples

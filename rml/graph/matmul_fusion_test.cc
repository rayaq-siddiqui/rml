#include "rml/graph/matmul_fusion.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"

namespace rml::graph {
namespace {

Tensor Sample(const Shape& shape, float scale) {
  Tensor t = Tensor::Empty(shape);
  for (std::int64_t i = 0; i < t.numel(); ++i) {
    t.data<float>()[i] = scale * std::sin(0.37f * static_cast<float>(i) + 0.1f);
  }
  return t;
}

class Builder {
 public:
  int Input(const Shape& shape) {
    const int id = Value(shape);
    graph_.inputs.push_back(id);
    return id;
  }
  int Constant(const Shape& shape, float scale) {
    const int id = Value(shape);
    graph_.constants.emplace_back(id, Sample(shape, scale));
    return id;
  }
  int Op(const std::string& op, std::vector<int> inputs, const Shape& shape,
         Json attrs = Json::object()) {
    const int id = Value(shape);
    Node node;
    node.op = op;
    node.inputs = std::move(inputs);
    node.outputs = {id};
    node.attrs = std::move(attrs);
    graph_.nodes.push_back(std::move(node));
    return id;
  }
  Graph Build(std::vector<int> outputs) {
    Graph g = graph_;
    g.outputs = std::move(outputs);
    return g;
  }

 private:
  int Value(const Shape& shape) {
    graph_.values.push_back({"v" + std::to_string(graph_.values.size()), DType::kF32, shape});
    return static_cast<int>(graph_.values.size()) - 1;
  }
  Graph graph_;
};

// The fused executor's steps, after checking its outputs against the unfused.
std::vector<Executor::StepInfo> ExpectFusedAgrees(const Graph& graph) {
  Expected<Executor> fused = Executor::Create(graph, {.fuse = true, .split_batch = false});
  Expected<Executor> plain = Executor::Create(graph, {.fuse = false, .split_batch = false});
  EXPECT_TRUE(fused.has_value()) << fused.status().ToString();
  EXPECT_TRUE(plain.has_value()) << plain.status().ToString();
  if (!fused.has_value() || !plain.has_value()) return {};
  std::vector<Tensor> inputs;
  for (int id : graph.inputs) {
    inputs.push_back(Sample(graph.values[static_cast<std::size_t>(id)].shape, 0.7f));
  }
  Expected<std::vector<Tensor>> x = fused->Run(inputs), y = plain->Run(inputs);
  EXPECT_TRUE(x.has_value()) << x.status().ToString();
  EXPECT_TRUE(y.has_value()) << y.status().ToString();
  if (!x.has_value() || !y.has_value()) return {};
  for (std::size_t o = 0; o < x->size(); ++o) {
    EXPECT_EQ((*x)[o].shape(), (*y)[o].shape());
    for (std::int64_t i = 0; i < (*x)[o].numel(); ++i) {
      const float want = (*y)[o].data<float>()[i];
      EXPECT_NEAR((*x)[o].data<float>()[i], want, 2e-5f * (1 + std::abs(want)))
          << "output " << o << " element " << i;
    }
  }
  return fused->step_info();
}

int Count(const std::vector<Executor::StepInfo>& steps, const std::string& op) {
  int count = 0;
  for (const Executor::StepInfo& step : steps) count += step.label == op ? 1 : 0;
  return count;
}

constexpr std::int64_t kRows = 40;  // Enough for every kernel to pack the weight.

TEST(MatMulFusionTest, FoldsABiasAndASummand) {
  Builder b;
  const int x = b.Input({kRows, 24}), u = b.Input({4, kRows / 4, 50});
  const int product = b.Op("matmul", {x, b.Constant({24, 50}, 0.3f)}, {kRows, 50});
  const int biased = b.Op("add", {b.Constant({50}, 1.0f), product}, {kRows, 50});
  const int view = b.Op("reshape", {biased}, {4, kRows / 4, 50}, {{"shape", {4, kRows / 4, 50}}});
  const int sum = b.Op("add", {view, u}, {4, kRows / 4, 50});
  const auto steps = ExpectFusedAgrees(b.Build({sum}));
  ASSERT_EQ(steps.size(), 1u);
  EXPECT_EQ(steps[0].label, kMatMulAdd);
  EXPECT_EQ(steps[0].nodes, 4);
}

TEST(MatMulFusionTest, KeepsAProductThatIsReadElsewhere) {
  Builder b;
  const int x = b.Input({kRows, 24});
  const int product = b.Op("matmul", {x, b.Constant({24, 50}, 0.3f)}, {kRows, 50});
  const int biased = b.Op("add", {product, b.Constant({50}, 1.0f)}, {kRows, 50});
  EXPECT_EQ(Count(ExpectFusedAgrees(b.Build({biased, product})), kMatMulAdd), 0);
}

// h_t = tanh(h_{t-1} V + (X W + b)[t]), the first step from a constant state's
// product, as exporters leave a zero state.
Graph Recurrence(std::int64_t steps, std::int64_t width, bool overlap) {
  Builder b;
  const int x = b.Input({steps, kRows, 16});
  const int product = b.Op("matmul", {x, b.Constant({16, width}, 0.2f)}, {steps, kRows, width});
  const int u = b.Op("add", {product, b.Constant({width}, 0.4f)}, {steps, kRows, width});
  const int v = b.Constant({width, width}, 0.01f), c = b.Constant({width}, 0.1f);
  int h = -1;
  for (std::int64_t t = 0; t < steps; ++t) {
    const std::int64_t at = overlap && t > 0 ? t - 1 : t;
    const int cut = b.Op("slice", {u}, {1, kRows, width},
                         {{"axes", {0}}, {"starts", {at}}, {"ends", {at + 1}}, {"steps", {1}}});
    const int in = b.Op("squeeze", {cut}, {kRows, width}, {{"axis", 0}});
    int sum;
    if (t == 0) {
      sum = b.Op("add", {in, b.Constant({width}, 0.3f)}, {kRows, width});
    } else {
      const int hv = b.Op("matmul", {h, v}, {kRows, width});
      sum = b.Op("add", {b.Op("add", {hv, c}, {kRows, width}), in}, {kRows, width});
    }
    h = b.Op("tanh", {sum}, {kRows, width});
  }
  return b.Build({h});
}

TEST(MatMulFusionTest, SinksALargeProjectionIntoTheSteps) {
  // 6 x 40 x 2200 projected elements outgrow L2; 6 x 40 x 100 do not.
  EXPECT_EQ(Count(ExpectFusedAgrees(Recurrence(6, 100, false)), kMatMulAdd), 6);
  const auto steps = ExpectFusedAgrees(Recurrence(6, 2200, false));
  // Five steps and the projection of the first step's own slice.
  EXPECT_EQ(Count(steps, kMatMulAdd), 6);
  EXPECT_EQ(Count(steps, "squeeze"), 1);
}

TEST(MatMulFusionTest, AgreesWhenSlicesRepeat) { ExpectFusedAgrees(Recurrence(6, 2200, true)); }

}  // namespace
}  // namespace rml::graph

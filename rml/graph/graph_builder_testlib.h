#ifndef RML_GRAPH_GRAPH_BUILDER_TESTLIB_H_
#define RML_GRAPH_GRAPH_BUILDER_TESTLIB_H_

// Builds small graphs in tests and checks the fused executor against the plain
// one.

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

inline Tensor Sample(const Shape& shape, float scale) {
  Tensor t = Tensor::Empty(shape);
  for (std::int64_t i = 0; i < t.numel(); ++i) {
    t.data<float>()[i] = scale * std::sin(0.37f * static_cast<float>(i) + 0.1f);
  }
  return t;
}

class GraphBuilder {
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
inline std::vector<Executor::StepInfo> ExpectFusedAgrees(const Graph& graph) {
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

inline int Count(const std::vector<Executor::StepInfo>& steps, const std::string& op) {
  int count = 0;
  for (const Executor::StepInfo& step : steps) count += step.label == op ? 1 : 0;
  return count;
}

}  // namespace rml::graph

#endif  // RML_GRAPH_GRAPH_BUILDER_TESTLIB_H_

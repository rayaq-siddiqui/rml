#include "rml/graph/fusion.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"
#include "rml/io/safetensors.h"

namespace rml::graph {
namespace {

constexpr char kDir[] = "rml/graph/testdata/";

Json TypeJson(const Shape& shape) {
  Json dims = Json::array();
  for (std::int64_t d : shape.dims()) dims.push_back(d);
  return {{"dtype", "f32"}, {"shape", dims}};
}

Json NodeJson(const std::string& op, std::vector<int> inputs, int output,
              Json attrs = Json::object()) {
  return {{"op", op}, {"inputs", inputs}, {"outputs", {output}}, {"attrs", attrs}};
}

Executor Build(const Json& j, bool fuse) {
  Expected<Graph> g = ParseGraph(j.dump(), nullptr);
  EXPECT_TRUE(g.has_value()) << g.status().ToString();
  Expected<Executor> e = Executor::Create(*std::move(g), {.fuse = fuse});
  EXPECT_TRUE(e.has_value()) << e.status().ToString();
  return *std::move(e);
}

Tensor Sample(const Shape& shape, float scale, float shift = 0) {
  Tensor t = Tensor::Empty(shape);
  for (std::int64_t i = 0; i < t.numel(); ++i) {
    t.data<float>()[i] = shift + scale * std::sin(0.37f * static_cast<float>(i) + 0.1f);
  }
  return t;
}

void ExpectSameOutputs(const Executor& a, const Executor& b, const std::vector<Tensor>& inputs,
                       float tol, const std::string& what) {
  Expected<std::vector<Tensor>> x = a.Run(inputs);
  Expected<std::vector<Tensor>> y = b.Run(inputs);
  ASSERT_TRUE(x.has_value()) << x.status().ToString();
  ASSERT_TRUE(y.has_value()) << y.status().ToString();
  ASSERT_EQ(x->size(), y->size());
  for (std::size_t o = 0; o < x->size(); ++o) {
    const Tensor p = (*x)[o].To(DType::kF32);
    const Tensor q = (*y)[o].To(DType::kF32);
    ASSERT_EQ(p.shape(), q.shape());
    for (std::int64_t i = 0; i < p.numel(); ++i) {
      ASSERT_NEAR(p.data<float>()[i], q.data<float>()[i], tol * (1 + std::abs(q.data<float>()[i])))
          << what << " output " << o << " element " << i;
    }
  }
}

// A tanh-GELU written out the way JAX and TensorFlow export it, followed by a
// bias add with a row operand and a scale with a per-row column operand.
Json GeluChain(const Shape& x, bool expose_intermediate) {
  const Shape row{x[x.rank() - 1]};
  std::vector<std::int64_t> col_dims(x.dims().begin(), x.dims().end());
  col_dims.back() = 1;
  const Shape col{std::span<const std::int64_t>(col_dims)};
  Json values = Json::array();
  values.push_back(TypeJson(x));    // 0 x
  values.push_back(TypeJson(row));  // 1 bias
  values.push_back(TypeJson(col));  // 2 per-row scale
  values.push_back(TypeJson({}));   // 3 0.044715
  values.push_back(TypeJson({}));   // 4 sqrt(2 / pi)
  values.push_back(TypeJson({}));   // 5 1
  values.push_back(TypeJson({}));   // 6 0.5
  for (int i = 7; i <= 16; ++i) values.push_back(TypeJson(x));
  Json nodes = {
      NodeJson("pow", {0}, 7, {{"exponent", 3.0}}),  // x^3
      NodeJson("mul", {3, 7}, 8),                    // 0.044715 x^3
      NodeJson("add", {0, 8}, 9),                    // x + ...
      NodeJson("mul", {4, 9}, 10),                   // c (...)
      NodeJson("tanh", {10}, 11),
      NodeJson("add", {5, 11}, 12),  // 1 + tanh
      NodeJson("mul", {0, 12}, 13),  // x (1 + tanh)
      NodeJson("mul", {6, 13}, 14),  // 0.5 x (1 + tanh)
      NodeJson("add", {14, 1}, 15),  // + bias (row)
      NodeJson("mul", {15, 2}, 16),  // * scale (column)
  };
  Json outputs = {16};
  if (expose_intermediate) outputs.push_back(11);  // tanh is also a graph output.
  return {{"format", "rml-graph"},
          {"version", 1},
          {"values", values},
          {"inputs", {0, 1, 2}},
          {"outputs", outputs},
          {"constants",
           {{{"value", 3}, {"data", {0.044715}}},
            {{"value", 4}, {"data", {0.7978845608}}},
            {{"value", 5}, {"data", {1.0}}},
            {{"value", 6}, {"data", {0.5}}}}},
          {"nodes", nodes}};
}

TEST(FusionTest, FusesAWrittenOutGeluAndBroadcastOperandsIntoOneStep) {
  for (const Shape& x : {Shape{3, 1000}, Shape{2, 4, 7}, Shape{1, 5}, Shape{64, 3000}}) {
    const Json j = GeluChain(x, false);
    const Executor fused = Build(j, true);
    const Executor plain = Build(j, false);
    ASSERT_EQ(fused.step_info().size(), 1u) << x.ToString();
    EXPECT_EQ(fused.step_info()[0].nodes, 10);
    EXPECT_EQ(fused.step_info()[0].label.rfind("fused(pow,mul,add", 0), 0u)
        << fused.step_info()[0].label;
    EXPECT_EQ(plain.step_info().size(), 10u);
    std::vector<std::int64_t> col(x.dims().begin(), x.dims().end());
    col.back() = 1;
    const std::vector<Tensor> inputs = {Sample(x, 3.0f), Sample(Shape{x[x.rank() - 1]}, 1.0f),
                                        Sample(Shape(std::span<const std::int64_t>(col)), 0.5f, 1)};
    ExpectSameOutputs(fused, plain, inputs, 1e-6f, x.ToString());
  }
}

TEST(FusionTest, AValueReadOutsideTheGroupBecomesASecondOutput) {
  const Json j = GeluChain(Shape{4, 64}, true);
  const Executor fused = Build(j, true);
  const Executor plain = Build(j, false);
  // tanh (node 4) is a graph output, so the group writes it as well as the
  // final value.
  const std::vector<Executor::StepInfo> steps = fused.step_info();
  ASSERT_EQ(steps.size(), 1u);
  EXPECT_EQ(steps[0].nodes, 10);
  ExpectSameOutputs(fused, plain,
                    {Sample({4, 64}, 3.0f), Sample({64}, 1.0f), Sample({4, 1}, 0.5f, 1)}, 1e-6f,
                    "exposed intermediate");
}

// One LSTM step as PyTorch exports it: the gate pre-activations get a bias
// and the input projection (through a reshape that adds a leading 1), are
// sliced into four gates, and update the cell state c and hidden state h.
Json LstmCell(std::int64_t batch, std::int64_t hidden) {
  const Shape gates{batch, 4 * hidden};
  const Shape gates3{1, batch, 4 * hidden};
  const Shape state{1, batch, hidden};
  Json values = Json::array();
  values.push_back(TypeJson(gates));              // 0 h W
  values.push_back(TypeJson(Shape{4 * hidden}));  // 1 bias
  values.push_back(TypeJson(gates));              // 2 x W
  values.push_back(TypeJson(state));              // 3 c
  values.push_back(TypeJson(gates));              // 4 + bias
  values.push_back(TypeJson(gates3));             // 5 reshape
  values.push_back(TypeJson(gates3));             // 6 + x W
  for (int i = 7; i <= 19; ++i) values.push_back(TypeJson(state));
  const auto gate = [&](int g, int out) {
    return NodeJson(
        "slice", {6}, out,
        {{"axes", {2}}, {"starts", {g * hidden}}, {"ends", {(g + 1) * hidden}}, {"steps", {1}}});
  };
  Json nodes = {
      NodeJson("add", {0, 1}, 4),
      NodeJson("reshape", {4}, 5, {{"shape", {1, batch, 4 * hidden}}}),
      NodeJson("add", {5, 2}, 6),
      gate(0, 7),
      gate(1, 8),
      gate(2, 9),
      gate(3, 10),
      NodeJson("sigmoid", {7}, 11),
      NodeJson("sigmoid", {8}, 12),
      NodeJson("tanh", {9}, 13),
      NodeJson("sigmoid", {10}, 14),
      NodeJson("mul", {12, 3}, 15),
      NodeJson("mul", {11, 13}, 16),
      NodeJson("add", {15, 16}, 17),  // new c
      NodeJson("tanh", {17}, 18),
      NodeJson("mul", {14, 18}, 19),  // new h
  };
  return {{"format", "rml-graph"},  {"version", 1},        {"values", values},
          {"inputs", {0, 1, 2, 3}}, {"outputs", {19, 17}}, {"constants", Json::array()},
          {"nodes", nodes}};
}

// A transformer MLP's bias add on the flat [batch * seq, d] matmul result, the
// reshape back to [batch, seq, d], then GELU and a per-token scale.
TEST(FusionTest, FusesAcrossAReshapeThatKeepsTheRows) {
  for (const auto& [batch, seq, d] : {std::tuple{2, 3, 8}, std::tuple{4, 65, 96}}) {
    const Shape flat{batch * seq, d};
    const Shape split{batch, seq, d};
    const Json j = {
        {"format", "rml-graph"},
        {"version", 1},
        {"values",
         {TypeJson(flat), TypeJson(Shape{d}), TypeJson(Shape{batch, seq, 1}), TypeJson(flat),
          TypeJson(split), TypeJson(split), TypeJson(split)}},
        {"inputs", {0, 1, 2}},
        {"outputs", {6}},
        {"constants", Json::array()},
        {"nodes",
         {NodeJson("add", {0, 1}, 3), NodeJson("reshape", {3}, 4, {{"shape", {batch, seq, d}}}),
          NodeJson("gelu", {4}, 5, {{"approximate", "tanh"}}), NodeJson("mul", {5, 2}, 6)}}};
    const Executor fused = Build(j, true);
    const Executor plain = Build(j, false);
    ASSERT_EQ(fused.step_info().size(), 1u) << split.ToString();
    EXPECT_EQ(fused.step_info()[0].nodes, 4);
    const std::vector<Tensor> inputs = {Sample(flat, 2.0f), Sample(Shape{d}, 1.0f),
                                        Sample(Shape{batch, seq, 1}, 0.5f, 1)};
    ExpectSameOutputs(fused, plain, inputs, 1e-6f, split.ToString());
  }
}

TEST(FusionTest, FusesAnLstmCellAcrossItsGateSlices) {
  for (const auto& [batch, hidden] : {std::pair{64, 256}, std::pair{3, 5}, std::pair{1, 700}}) {
    const Json j = LstmCell(batch, hidden);
    const Executor fused = Build(j, true);
    const Executor plain = Build(j, false);
    // The gate sums, the four slices (free views), and the cell update.
    const std::vector<Executor::StepInfo> steps = fused.step_info();
    ASSERT_EQ(steps.size(), 6u);
    EXPECT_EQ(steps[0].label, "fused(add,reshape,add)");
    EXPECT_EQ(steps[5].nodes, 9);
    const std::vector<Tensor> inputs = {
        Sample({batch, 4 * hidden}, 2.0f), Sample({4 * hidden}, 1.0f),
        Sample({batch, 4 * hidden}, 1.5f, 0.3f), Sample({1, batch, hidden}, 1.0f)};
    ExpectSameOutputs(fused, plain, inputs, 1e-6f,
                      std::to_string(batch) + "x" + std::to_string(hidden));
  }
}

// conv2d followed by a per-channel constant add, as JAX and TensorFlow export
// a conv bias.
Json ConvBias(const Shape& bias, bool expose_conv) {
  Json values = Json::array();
  values.push_back(TypeJson({2, 3, 9, 9}));  // 0 x
  values.push_back(TypeJson({5, 3, 3, 3}));  // 1 w
  values.push_back(TypeJson(bias));          // 2 bias
  values.push_back(TypeJson({2, 5, 5, 5}));  // 3 conv
  values.push_back(TypeJson({2, 5, 5, 5}));  // 4 conv + bias
  Json outputs = {4};
  if (expose_conv) outputs.push_back(3);
  return {{"format", "rml-graph"},
          {"version", 1},
          {"values", values},
          {"inputs", {0, 1}},
          {"outputs", outputs},
          {"constants", {{{"value", 2}, {"data", {0.5, -1.0, 2.0, 0.25, -3.0}}}}},
          {"nodes",
           {NodeJson("conv2d", {0, 1}, 3, {{"stride", 2}, {"padding", 1}}),
            NodeJson("add", {2, 3}, 4)}}};
}

TEST(FusionTest, FoldsAPerChannelConstantAddIntoTheConv) {
  const std::vector<Tensor> inputs = {Sample({2, 3, 9, 9}, 1.0f), Sample({5, 3, 3, 3}, 0.5f)};
  for (const Shape& bias : {Shape{1, 5, 1, 1}, Shape{5, 1, 1}}) {
    const Json j = ConvBias(bias, false);
    const Executor fused = Build(j, true);
    const Executor plain = Build(j, false);
    ASSERT_EQ(fused.step_info().size(), 1u) << bias.ToString();
    EXPECT_EQ(fused.step_info()[0].label, "conv2d+add");
    EXPECT_EQ(fused.step_info()[0].nodes, 2);
    ExpectSameOutputs(fused, plain, inputs, 1e-6f, bias.ToString());
  }
  // The conv's own output is read elsewhere, so it stays a separate step.
  const Json exposed = ConvBias(Shape{1, 5, 1, 1}, true);
  EXPECT_EQ(Build(exposed, true).step_info().size(), 2u);
  ExpectSameOutputs(Build(exposed, true), Build(exposed, false), inputs, 1e-6f, "exposed");
}

// Every committed fixture gives the same result fused and unfused, and fusion
// shrinks the decomposed JAX and TensorFlow graphs.
// h_t = decay * (h_{t-1} + x_t) unrolled over the slices of x [B, T, D], with
// the h_t concatenated along the width.
Json UnrolledScan(std::int64_t batch, int steps, std::int64_t width, bool expose_a_state) {
  Json values = {TypeJson({batch, steps, width}), TypeJson({width}), TypeJson({batch, width})};
  Json nodes = Json::array();
  std::vector<int> states;
  int h = 2;
  const auto value = [&](const Shape& shape) {
    values.push_back(TypeJson(shape));
    return static_cast<int>(values.size()) - 1;
  };
  for (int t = 0; t < steps; ++t) {
    const int cut = value({batch, 1, width});
    nodes.push_back(NodeJson("slice", {0}, cut,
                             {{"axes", {1}}, {"starts", {t}}, {"ends", {t + 1}}, {"steps", {1}}}));
    const int x = value({batch, width});
    nodes.push_back(NodeJson("squeeze", {cut}, x, {{"axis", 1}}));
    const int sum = value({batch, width});
    nodes.push_back(NodeJson("add", {h, x}, sum));
    h = value({batch, width});
    nodes.push_back(NodeJson("mul", {1, sum}, h));
    states.push_back(h);
  }
  const int joined = value({batch, steps * width});
  nodes.push_back(NodeJson("concat", states, joined, {{"axis", 1}}));
  Json outputs = {joined};
  if (expose_a_state) outputs.push_back(states[1]);
  return {{"format", "rml-graph"}, {"version", 1},       {"values", values},
          {"inputs", {0, 1, 2}},   {"outputs", outputs}, {"constants", Json::array()},
          {"nodes", nodes}};
}

TEST(FusionTest, FusesAnUnrolledScanIntoItsConcatenatedStates) {
  for (const std::int64_t batch : {std::int64_t{1}, std::int64_t{3}}) {
    for (const std::int64_t width : {std::int64_t{5}, std::int64_t{700}}) {
      for (const bool expose_a_state : {false, true}) {
        const Json j = UnrolledScan(batch, 6, width, expose_a_state);
        const Executor fused = Build(j, true);
        const std::vector<Tensor> inputs = {Sample({batch, 6, width}, 1.0f), Sample({width}, 0.9f),
                                            Sample({batch, width}, 0.5f)};
        ExpectSameOutputs(fused, Build(j, false), inputs, 1e-6f, "scan");
        // The slices and squeezes, the recurrence, and the concat only when it
        // could not be written in place.
        EXPECT_EQ(fused.step_info().size(), expose_a_state ? 14u : 13u);
      }
    }
  }
}

TEST(FusionTest, HoistsViewsToJustAfterTheirInput) {
  Expected<Graph> g = ParseGraph(UnrolledScan(2, 3, 4, false).dump(), nullptr);
  ASSERT_TRUE(g.has_value()) << g.status().ToString();
  HoistViews(&*g, g->values);
  std::vector<std::string> ops;
  for (const Node& node : g->nodes) ops.push_back(node.op);
  EXPECT_EQ(ops,
            (std::vector<std::string>{"slice", "slice", "slice", "squeeze", "squeeze", "squeeze",
                                      "add", "mul", "add", "mul", "add", "mul", "concat"}));
}

TEST(FusionTest, FixturesAgreeFusedAndUnfused) {
  int fused_somewhere = 0;
  for (const auto& entry : std::filesystem::directory_iterator(kDir)) {
    if (entry.path().extension() != ".json") continue;
    const std::string stem = (entry.path().parent_path() / entry.path().stem()).string();
    Expected<Graph> g1 = LoadGraph(stem);
    Expected<Graph> g2 = LoadGraph(stem);
    ASSERT_TRUE(g1.has_value() && g2.has_value());
    Expected<Executor> fused = Executor::Create(*std::move(g1), {.fuse = true});
    Expected<Executor> plain = Executor::Create(*std::move(g2), {.fuse = false});
    ASSERT_TRUE(fused.has_value() && plain.has_value()) << stem;
    Expected<io::SafetensorsReader> golden =
        io::SafetensorsReader::Open(stem + ".golden.safetensors");
    ASSERT_TRUE(golden.has_value());
    std::vector<Tensor> inputs;
    for (std::size_t i = 0; i < fused->graph().inputs.size(); ++i) {
      inputs.push_back(*golden->Get("input." + std::to_string(i)));
    }
    ExpectSameOutputs(*fused, *plain, inputs, 1e-6f, stem);
    if (fused->step_info().size() < plain->step_info().size()) ++fused_somewhere;
  }
  EXPECT_GE(fused_somewhere, 20);
}

}  // namespace
}  // namespace rml::graph

#include "rml/graph/matmul_fusion.h"

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"
#include "rml/graph/graph_builder_testlib.h"
#include "rml/linalg/gemm.h"

namespace rml::graph {
namespace {

constexpr std::int64_t kRows = 40;  // Enough for every kernel to pack the weight.

TEST(MatMulFusionTest, FoldsABiasAndASummand) {
  GraphBuilder b;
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
  GraphBuilder b;
  const int x = b.Input({kRows, 24});
  const int product = b.Op("matmul", {x, b.Constant({24, 50}, 0.3f)}, {kRows, 50});
  const int biased = b.Op("add", {product, b.Constant({50}, 1.0f)}, {kRows, 50});
  EXPECT_EQ(Count(ExpectFusedAgrees(b.Build({biased, product})), kMatMulAdd), 0);
}

// h_t = tanh(h_{t-1} V + (X W + b)[t]), the first step from a constant state's
// product, as exporters leave a zero state.
Graph Recurrence(std::int64_t steps, std::int64_t width, bool overlap) {
  GraphBuilder b;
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

TEST(MatMulFusionTest, SinksTheProjectionIntoTheSteps) {
  const auto steps = ExpectFusedAgrees(Recurrence(6, 100, false));
  // Five steps and the projection of the first step's own slice.
  EXPECT_EQ(Count(steps, kMatMulAdd), 6);
  EXPECT_EQ(Count(steps, "squeeze"), 1);
}

TEST(MatMulFusionTest, AgreesWhenSlicesRepeat) { ExpectFusedAgrees(Recurrence(6, 100, true)); }

int CountCells(const std::vector<Executor::StepInfo>& steps) {
  int cells = 0;
  for (const Executor::StepInfo& step : steps) cells += step.label.starts_with("cell(") ? 1 : 0;
  return cells;
}

bool HasCells() {
  const Tensor w = Sample({4, 32}, 1.0f);
  return linalg::SupportsColumns(linalg::PackedB(linalg::RowMajor(w.data<float>(), 4, 32, 32)));
}

TEST(CellFusionTest, RunsAnActivationWithItsProduct) {
  // The first step has no product of its own.
  EXPECT_EQ(CountCells(ExpectFusedAgrees(Recurrence(6, 128, false))), HasCells() ? 5 : 0);
}

// LSTM-like steps: a product cut into gates, two states, row operands, and a
// reshape between the product and its slices.
TEST(CellFusionTest, RunsGatesWithTheirProduct) {
  for (const std::int64_t rows : {kRows, std::int64_t{200}}) {
    for (const std::int64_t units : {64, 96, 640}) {
      for (const bool expose_a_gate : {false, true}) {
        GraphBuilder b;
        const Shape state{rows, units}, wide{1, rows, 3 * units};
        const int x = b.Input({rows, 20});
        int h = b.Input(state), c = b.Input(state);
        const int w = b.Constant({20, 3 * units}, 0.2f);
        const int v = b.Constant({units, 3 * units}, 0.02f);
        std::vector<int> outputs;
        for (int t = 0; t < 3; ++t) {
          const int xw = b.Op("matmul", {x, w}, {rows, 3 * units});
          const int hv = b.Op("matmul", {h, v}, {rows, 3 * units});
          const int sum = b.Op("add", {hv, b.Constant({3 * units}, 0.1f)}, {rows, 3 * units});
          const int u = b.Op("reshape", {b.Op("add", {sum, xw}, {rows, 3 * units})}, wide,
                             {{"shape", {1, rows, 3 * units}}});
          std::vector<int> gates;
          for (int g = 0; g < 3; ++g) {
            gates.push_back(b.Op("slice", {u}, {1, rows, units},
                                 {{"axes", {2}},
                                  {"starts", {g * units}},
                                  {"ends", {(g + 1) * units}},
                                  {"steps", {1}}}));
          }
          const int f = b.Op("sigmoid", {gates[0]}, {1, rows, units});
          const int o = b.Op("sigmoid", {gates[1]}, {1, rows, units});
          const int g = b.Op("tanh", {gates[2]}, {1, rows, units});
          const int kept = b.Op("mul", {f, c}, {1, rows, units});
          c = b.Op("add", {kept, g}, {1, rows, units});
          const int next = b.Op("mul", {o, b.Op("tanh", {c}, {1, rows, units})}, {1, rows, units});
          h = b.Op("reshape", {next}, state, {{"shape", {rows, units}}});
          if (expose_a_gate) outputs.push_back(gates[1]);
        }
        outputs.push_back(h);
        outputs.push_back(c);
        const auto steps = ExpectFusedAgrees(b.Build(outputs));
        EXPECT_EQ(CountCells(steps), HasCells() && !expose_a_gate ? 3 : 0);
      }
    }
  }
}

}  // namespace
}  // namespace rml::graph

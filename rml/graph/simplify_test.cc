#include "rml/graph/simplify.h"

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/graph/graph.h"
#include "rml/graph/graph_builder_testlib.h"

namespace rml::graph {
namespace {

// Three states [1, 2, 4] and [2, 2, 4] stacked, optionally moved to [2, n, 4], and
// steps [begin, end) taken from them.
Graph StackAndSlice(bool transposed, std::int64_t begin, std::int64_t end) {
  GraphBuilder b;
  const int x = b.Input({1, 2, 4}), y = b.Input({2, 2, 4});
  const int unused = b.Op("exp", {x}, {1, 2, 4});
  int stack = b.Op("concat", {unused, b.Op("tanh", {y}, {2, 2, 4}), b.Op("neg", {x}, {1, 2, 4})},
                   {4, 2, 4}, {{"axis", 0}});
  if (transposed) stack = b.Op("transpose", {stack}, {2, 4, 4}, {{"perm", {1, 0, 2}}});
  const std::int64_t n = end - begin;
  const int out =
      b.Op("slice", {stack}, transposed ? Shape{2, n, 4} : Shape{n, 2, 4},
           {{"axes", {transposed ? 1 : 0}}, {"starts", {begin}}, {"ends", {end}}, {"steps", {1}}});
  return b.Build({out});
}

std::vector<std::string> OpsAfter(Graph graph) {
  SelectFromConcats(&graph, graph.values);
  std::vector<std::string> ops;
  for (const Node& node : graph.nodes) ops.push_back(node.op);
  return ops;
}

using Ops = std::vector<std::string>;

TEST(SimplifyTest, ReadsOnePartOfAConcat) {
  EXPECT_EQ(OpsAfter(StackAndSlice(false, 3, 4)), (Ops{"neg", "slice"}));
  EXPECT_EQ(OpsAfter(StackAndSlice(true, 3, 4)), (Ops{"neg", "transpose"}));
  EXPECT_EQ(OpsAfter(StackAndSlice(true, 1, 3)), (Ops{"tanh", "transpose"}));
}

TEST(SimplifyTest, KeepsSlicesThatCutOrSpanParts) {
  EXPECT_EQ(OpsAfter(StackAndSlice(true, 1, 2)).size(), 6u);
  EXPECT_EQ(OpsAfter(StackAndSlice(false, 0, 3)).size(), 5u);
}

TEST(SimplifyTest, ResultsAgree) {
  for (const bool transposed : {false, true}) {
    for (std::int64_t begin = 0; begin < 4; ++begin) {
      for (std::int64_t end = begin + 1; end <= 4; ++end) {
        ExpectFusedAgrees(StackAndSlice(transposed, begin, end));
      }
    }
  }
}

// A scan as JAX exports it: x moved to time first, reshapes instead of squeezes,
// and the states stacked time first and moved back.
Graph TimeFirstScan(std::int64_t batch, std::int64_t steps, std::int64_t width, bool expose_stack) {
  GraphBuilder b;
  const int x = b.Op("transpose", {b.Input({batch, steps, width})}, {steps, batch, width},
                     {{"perm", {1, 0, 2}}});
  const int decay = b.Input({width});
  int state = b.Input({batch, width});
  std::vector<int> states;
  for (std::int64_t t = 0; t < steps; ++t) {
    const int slice = b.Op("slice", {x}, {1, batch, width},
                           {{"axes", {0}}, {"starts", {t}}, {"ends", {t + 1}}, {"steps", {1}}});
    const int now = b.Op("reshape", {slice}, {batch, width}, {{"shape", {batch, width}}});
    state = b.Op("add", {b.Op("mul", {decay, state}, {batch, width}), now}, {batch, width});
    states.push_back(state);
  }
  for (int& s : states) {
    s = b.Op("reshape", {s}, {1, batch, width}, {{"shape", {1, batch, width}}});
  }
  const int stack = b.Op("concat", states, {steps, batch, width}, {{"axis", 0}});
  const int out = b.Op("transpose", {stack}, {batch, steps, width}, {{"perm", {1, 0, 2}}});
  return b.Build(expose_stack ? std::vector<int>{out, stack} : std::vector<int>{out});
}

TEST(SimplifyTest, StacksAScanInPlace) {
  for (const std::int64_t batch : {std::int64_t{1}, std::int64_t{3}}) {
    for (const std::int64_t width : {std::int64_t{5}, std::int64_t{700}}) {
      const std::vector<Executor::StepInfo> steps =
          ExpectFusedAgrees(TimeFirstScan(batch, 4, width, false));
      EXPECT_EQ(Count(steps, "fused(mul,add,mul,add,mul,add,mul,add,concat)"), 1);
      EXPECT_EQ(Count(steps, "concat"), 0);
      EXPECT_EQ(Count(steps, "transpose"), 1);  // Of the input.
    }
  }
}

TEST(SimplifyTest, KeepsAStackThatIsReadTimeFirst) {
  EXPECT_EQ(Count(ExpectFusedAgrees(TimeFirstScan(2, 4, 5, true)), "transpose"), 2);
}

}  // namespace
}  // namespace rml::graph

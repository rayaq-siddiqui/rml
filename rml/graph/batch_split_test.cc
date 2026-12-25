#include "rml/graph/batch_split.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/core/thread_pool.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"

namespace rml::graph {
namespace {

// Builds graphs value by value; inputs come first, then nodes.
class Builder {
 public:
  int Input(const Shape& shape) {
    const int id = Value(shape, DType::kF32);
    json_["inputs"].push_back(id);
    shapes_.push_back(shape);
    return id;
  }
  int Constant(const Tensor& t) {
    const int id = Value(t.shape(), DType::kF32);
    Json data = Json::array();
    for (std::int64_t i = 0; i < t.numel(); ++i) data.push_back(t.data<float>()[i]);
    json_["constants"].push_back({{"value", id}, {"data", data}});
    return id;
  }
  int Op(const std::string& op, const std::vector<int>& in, const Shape& out,
         Json attrs = Json::object()) {
    const int id = Value(out, DType::kF32);
    json_["nodes"].push_back({{"op", op}, {"inputs", in}, {"outputs", {id}}, {"attrs", attrs}});
    return id;
  }
  Graph Build(const std::vector<int>& outputs) {
    json_["outputs"] = outputs;
    Expected<Graph> g = ParseGraph(json_.dump(), nullptr);
    EXPECT_TRUE(g.has_value()) << g.status().ToString();
    return *std::move(g);
  }
  std::vector<Tensor> Inputs() const {
    std::vector<Tensor> inputs;
    for (const Shape& s : shapes_) inputs.push_back(Ramp(s));
    return inputs;
  }
  static Tensor Ramp(const Shape& shape) {
    Tensor t = Tensor::Empty(shape);
    for (std::int64_t i = 0; i < t.numel(); ++i) {
      t.data<float>()[i] = static_cast<float>((i * 37) % 101) / 50.0f - 1.0f;
    }
    return t;
  }

 private:
  int Value(const Shape& shape, DType dtype) {
    const auto id = static_cast<int>(json_["values"].size());
    json_["values"].push_back(
        {{"name", "v" + std::to_string(id)},
         {"dtype", std::string(DTypeName(dtype))},
         {"shape", std::vector<std::int64_t>(shape.dims().begin(), shape.dims().end())}});
    return id;
  }
  Json json_ = {{"format", "rml-graph"},      {"version", 1},
                {"producer", "test"},         {"values", Json::array()},
                {"inputs", Json::array()},    {"outputs", Json::array()},
                {"constants", Json::array()}, {"nodes", Json::array()}};
  std::vector<Shape> shapes_;
};

std::vector<Tensor> RunUnsplit(Graph graph, const std::vector<Tensor>& inputs) {
  Expected<Executor> e = Executor::Create(std::move(graph), {.split_batch = false});
  EXPECT_TRUE(e.has_value()) << e.status().ToString();
  Expected<std::vector<Tensor>> out = e->Run(inputs);
  EXPECT_TRUE(out.has_value()) << out.status().ToString();
  return *std::move(out);
}

// Every part of the split graph must give its rows of the whole graph's output.
void ExpectSplitMatches(const Graph& graph, const std::vector<Tensor>& inputs, std::int64_t parts) {
  const std::optional<Graph> part = SplitBatch(graph, parts);
  ASSERT_TRUE(part.has_value());
  const std::vector<Tensor> want = RunUnsplit(graph, inputs);
  for (std::int64_t p = 0; p < parts; ++p) {
    std::vector<Tensor> in;
    for (const Tensor& x : inputs) {
      const std::int64_t rows = x.dim(0) / parts;
      in.push_back(x.Slice(0, p * rows, (p + 1) * rows).Contiguous());
    }
    const std::vector<Tensor> got = RunUnsplit(*part, in);
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t o = 0; o < got.size(); ++o) {
      const std::int64_t n = got[o].numel();
      ASSERT_EQ(n * parts, want[o].numel());
      for (std::int64_t i = 0; i < n; ++i) {
        ASSERT_NEAR(got[o].data<float>()[i], want[o].data<float>()[p * n + i], 1e-5f)
            << "part " << p << " output " << o << " at " << i;
      }
    }
  }
}

TEST(SplitBatchTest, FollowsTheBatchThroughMergedAndMovedAxes) {
  Builder b;
  const int x = b.Input({4, 3, 8});
  const int w = b.Constant(Builder::Ramp({8, 6}));
  int v = b.Op("reshape", {x}, {12, 8}, {{"shape", {12, 8}}});
  v = b.Op("matmul", {v, w}, {12, 6});
  v = b.Op("reshape", {v}, {4, 3, 2, 3}, {{"shape", {4, 3, 2, 3}}});
  v = b.Op("transpose", {v}, {2, 4, 3, 3}, {{"perm", {2, 0, 1, 3}}});
  v = b.Op("softmax", {v}, {2, 4, 3, 3}, {{"axis", -1}});
  v = b.Op("reduce_sum", {v}, {4, 3, 3}, {{"axes", {0}}, {"keep_dims", false}});
  const int s = b.Op("slice", {v}, {4, 1, 3},
                     {{"axes", {0, 1}}, {"starts", {0, 1}}, {"ends", {4, 2}}, {"steps", {1, 1}}});
  v = b.Op("concat", {v, s}, {4, 4, 3}, {{"axis", 1}});
  const Graph g = b.Build({v});
  ExpectSplitMatches(g, b.Inputs(), 2);
  ExpectSplitMatches(g, b.Inputs(), 4);
}

TEST(SplitBatchTest, CutsAConstantThatRepeatsForEveryExample) {
  Tensor token = Tensor::Empty({4, 1, 3});
  for (std::int64_t i = 0; i < token.numel(); ++i) {
    token.data<float>()[i] = static_cast<float>(i % 3);
  }
  Builder b;
  const int x = b.Input({4, 2, 3});
  const int c = b.Constant(token);
  const Graph g = b.Build({b.Op("concat", {c, x}, {4, 3, 3}, {{"axis", 1}})});
  ExpectSplitMatches(g, b.Inputs(), 2);
}

TEST(SplitBatchTest, RefusesAConstantThatDiffersBetweenExamples) {
  Builder b;
  const int x = b.Input({4, 3});
  const int c = b.Constant(Builder::Ramp({4, 3}));
  EXPECT_FALSE(SplitBatch(b.Build({b.Op("add", {x, c}, {4, 3})}), 2).has_value());
}

TEST(SplitBatchTest, RefusesOpsThatMixExamples) {
  const auto refuses = [](const Shape& in, const std::string& op, const Shape& out,
                          const Json& attrs) {
    Builder b;
    const int v = b.Op(op, {b.Input(in)}, out, attrs);
    return !SplitBatch(b.Build({v}), 2).has_value();
  };
  EXPECT_TRUE(refuses({4, 3}, "softmax", {4, 3}, {{"axis", 0}}));
  EXPECT_TRUE(refuses({4, 4}, "transpose", {4, 4}, {{"perm", {1, 0}}}));
  EXPECT_TRUE(refuses({4, 3}, "reduce_sum", {1, 3}, {{"axes", {0}}, {"keep_dims", true}}));
  EXPECT_TRUE(refuses({4, 3}, "reshape", {3, 4}, {{"shape", {3, 4}}}));
  EXPECT_TRUE(refuses({4, 3}, "layer_norm", {4, 3}, {{"num_axes", 2}, {"eps", 1e-5}}));
  EXPECT_TRUE(refuses({4, 3}, "slice", {2, 3},
                      {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}, {"steps", {1}}}));

  Builder b;
  const int x = b.Input({4, 4});
  EXPECT_FALSE(SplitBatch(b.Build({b.Op("matmul", {x, x}, {4, 4})}), 2).has_value());
}

TEST(SplitBatchTest, NeedsADivisibleSharedBatch) {
  Builder b;
  const Graph g = b.Build({b.Op("relu", {b.Input({6, 2})}, {6, 2})});
  EXPECT_EQ(BatchSize(g), 6);
  EXPECT_TRUE(SplitBatch(g, 3).has_value());
  EXPECT_FALSE(SplitBatch(g, 4).has_value());
  EXPECT_FALSE(SplitBatch(g, 1).has_value());

  Builder c;
  const int x = c.Input({4, 2});
  const int y = c.Input({1, 2});
  EXPECT_EQ(BatchSize(c.Build({c.Op("add", {x, y}, {4, 2})})), 1);
}

// Enough work to be split over 2 to 32 threads.
TEST(ExecutorSplitTest, MatchesTheUnsplitRunAndRepeats) {
  Builder b;
  const int x = b.Input({512, 4, 96});
  const int w = b.Constant(Builder::Ramp({96, 200}));
  int v = b.Op("reshape", {x}, {2048, 96}, {{"shape", {2048, 96}}});
  v = b.Op("matmul", {v, w}, {2048, 200});
  v = b.Op("tanh", {v}, {2048, 200});
  const int sum = b.Op("reduce_sum", {v}, {2048}, {{"axes", {1}}, {"keep_dims", false}});
  const Graph g = b.Build({v, sum});
  const std::vector<Tensor> want = RunUnsplit(g, b.Inputs());

  Expected<Executor> e = Executor::Create(g);
  ASSERT_TRUE(e.has_value()) << e.status().ToString();
  const int threads = ThreadPool::Default().num_threads();
  if (threads > 1 && threads <= 32) {
    EXPECT_GT(e->batch_parts(), 1);
  }
  for (int run = 0; run < 3; ++run) {
    Expected<std::vector<Tensor>> got = e->Run(b.Inputs());
    ASSERT_TRUE(got.has_value()) << got.status().ToString();
    for (std::size_t o = 0; o < want.size(); ++o) {
      ASSERT_EQ((*got)[o].shape(), want[o].shape());
      for (std::int64_t i = 0; i < want[o].numel(); ++i) {
        ASSERT_NEAR((*got)[o].data<float>()[i], want[o].data<float>()[i], 1e-4f);
      }
    }
  }
  std::vector<double> step_ms;
  ASSERT_TRUE(e->RunProfiled(b.Inputs(), step_ms).has_value());
  EXPECT_EQ(step_ms.size(), e->step_info().size());
  const std::vector<Tensor> bad = {Tensor::Zeros({2, 4, 96})};
  EXPECT_EQ(e->Run(bad).status().code(), StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::graph

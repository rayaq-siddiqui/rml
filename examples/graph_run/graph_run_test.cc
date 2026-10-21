#include "examples/graph_run/graph_run.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"

namespace rml::graph_run {
namespace {

constexpr char kStem[] = "rml/graph/testdata/torch_mlp";

graph::Executor Load() {
  Expected<graph::Graph> g = graph::LoadGraph(kStem);
  EXPECT_TRUE(g.has_value()) << g.status().ToString();
  Expected<graph::Executor> e = graph::Executor::Create(*std::move(g));
  EXPECT_TRUE(e.has_value()) << e.status().ToString();
  return *std::move(e);
}

TEST(GraphRunTest, ChecksAgainstTheGoldenOutputs) {
  const graph::Executor e = Load();
  const std::string golden = std::string(kStem) + ".golden.safetensors";
  Expected<std::vector<Tensor>> inputs = LoadInputs(e, golden);
  ASSERT_TRUE(inputs.has_value()) << inputs.status().ToString();
  Expected<std::vector<Tensor>> outputs = e.Run(*inputs);
  ASSERT_TRUE(outputs.has_value());
  Expected<float> error = MaxAbsError(*outputs, golden);
  ASSERT_TRUE(error.has_value()) << error.status().ToString();
  EXPECT_LT(*error, 1e-5f);
}

TEST(GraphRunTest, WrittenOutputsReadBackAsTheirOwnReference) {
  const graph::Executor e = Load();
  const std::string golden = std::string(kStem) + ".golden.safetensors";
  Expected<std::vector<Tensor>> inputs = LoadInputs(e, golden);
  ASSERT_TRUE(inputs.has_value());
  Expected<std::vector<Tensor>> outputs = e.Run(*inputs);
  ASSERT_TRUE(outputs.has_value());
  const std::string path = testing::TempDir() + "/graph_run_outputs.safetensors";
  ASSERT_TRUE(WriteOutputs(*outputs, path).ok());
  Expected<float> error = MaxAbsError(*outputs, path);
  ASSERT_TRUE(error.has_value()) << error.status().ToString();
  EXPECT_EQ(*error, 0.0f);
}

TEST(GraphRunTest, ProfileCoversEveryNode) {
  const graph::Executor e = Load();
  Expected<std::vector<Tensor>> inputs = LoadInputs(e, "");
  ASSERT_TRUE(inputs.has_value());
  Expected<std::vector<OpTime>> profile = ProfileOps(e, *inputs, 3);
  ASSERT_TRUE(profile.has_value()) << profile.status().ToString();
  int nodes = 0;
  for (std::size_t i = 0; i < profile->size(); ++i) {
    nodes += (*profile)[i].nodes;
    EXPECT_GE((*profile)[i].ms_per_run, 0.0);
    if (i > 0) {
      EXPECT_LE((*profile)[i].ms_per_run, (*profile)[i - 1].ms_per_run);
    }
  }
  EXPECT_EQ(nodes, static_cast<int>(e.graph().nodes.size()));
}

TEST(GraphRunTest, DefaultsToZeroInputs) {
  const graph::Executor e = Load();
  Expected<std::vector<Tensor>> inputs = LoadInputs(e, "");
  ASSERT_TRUE(inputs.has_value());
  ASSERT_EQ(inputs->size(), 1u);
  EXPECT_EQ((*inputs)[0].shape(),
            e.graph().values[static_cast<std::size_t>(e.graph().inputs[0])].shape);
  EXPECT_TRUE(e.Run(*inputs).has_value());
}

TEST(GraphRunTest, ReportsAMissingReference) {
  const graph::Executor e = Load();
  EXPECT_FALSE(MaxAbsError({}, "does/not/exist.safetensors").has_value());
}

TEST(GraphRunTest, SummarizeUsesNearestRank) {
  const LatencyStats s = Summarize({5, 1, 4, 2, 3, 6, 7, 8, 9, 10});
  EXPECT_EQ(s.iterations, 10);
  EXPECT_DOUBLE_EQ(s.min_ms, 1);
  EXPECT_DOUBLE_EQ(s.p10_ms, 1);
  EXPECT_DOUBLE_EQ(s.median_ms, 5);
  EXPECT_DOUBLE_EQ(s.p90_ms, 9);
  EXPECT_DOUBLE_EQ(s.mean_ms, 5.5);
  EXPECT_EQ(Summarize({}).iterations, 0);
}

TEST(GraphRunTest, TimesAndReportsJson) {
  const graph::Executor e = Load();
  Expected<std::vector<Tensor>> inputs = LoadInputs(e, "");
  ASSERT_TRUE(inputs.has_value());
  Expected<LatencyStats> stats = Time(e, *inputs, 1, 3);
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->iterations, 3);
  EXPECT_LE(stats->min_ms, stats->median_ms);
  Report report{"m", 2, 1.5, 0.25f, *stats, {}};
  const nlohmann::json j = nlohmann::json::parse(ToJson(report));
  EXPECT_EQ(j["model"], "m");
  EXPECT_EQ(j["threads"], 2);
  EXPECT_FLOAT_EQ(j["max_abs_error"].get<float>(), 0.25f);
  EXPECT_EQ(j["iterations"], 3);
  EXPECT_TRUE(j.contains("median_ms"));
  EXPECT_FALSE(nlohmann::json::parse(ToJson(Report{"m", 1, 0, {}, {}, {}})).contains("median_ms"));
}

}  // namespace
}  // namespace rml::graph_run

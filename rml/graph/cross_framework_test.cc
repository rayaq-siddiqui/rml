// For every zoo model, the PyTorch, JAX and TensorFlow versions were given
// the same weights and the same inputs by tools/make_graph_fixtures.py, and
// each was exported twice: directly from the framework's own graph, and
// through StableHLO. This test runs all six exported graphs in rml and checks
// that all twelve results (each route's framework output and its rml output)
// agree pairwise.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"
#include "rml/io/safetensors.h"

namespace rml::graph {
namespace {

constexpr char kDir[] = "rml/graph/testdata/";
constexpr float kTol = 1e-5f;
// Fixture name prefixes: the direct exporters and the StableHLO importer.
const char* const kRoutes[] = {"torch",           "jax",           "tf",
                               "stablehlo_torch", "stablehlo_jax", "stablehlo_tf"};

// The model a fixture stem names, without its route prefix.
std::string ModelOf(const std::string& stem) {
  const std::string rest = stem.starts_with("stablehlo_") ? stem.substr(10) : stem;
  return rest.substr(rest.find('_') + 1);
}

// Models with a fixture from every route.
std::vector<std::string> Models() {
  std::set<std::string> stems;
  for (const auto& entry : std::filesystem::directory_iterator(kDir)) {
    if (entry.path().extension() == ".json") stems.insert(entry.path().stem().string());
  }
  std::vector<std::string> models;
  for (const std::string& stem : stems) {
    if (!stem.starts_with("torch_")) continue;
    const std::string model = stem.substr(6);
    if (std::all_of(std::begin(kRoutes), std::end(kRoutes), [&](const char* route) {
          return stems.contains(std::string(route) + "_" + model);
        })) {
      models.push_back(model);
    }
  }
  return models;
}

struct Result {
  std::string name;
  std::vector<Tensor> outputs;
};

Tensor AsF32(const Tensor& t) { return t.Contiguous().To(DType::kF32); }

float MaxAbsDiff(const Tensor& a, const Tensor& b) {
  const Tensor x = AsF32(a);
  const Tensor y = AsF32(b);
  float worst = 0;
  for (std::int64_t i = 0; i < x.numel(); ++i) {
    const float d = std::abs(x.data<float>()[i] - y.data<float>()[i]);
    worst = std::isnan(d) ? INFINITY : std::max(worst, d);
  }
  return worst;
}

class CrossFrameworkTest : public testing::TestWithParam<std::string> {};

TEST_P(CrossFrameworkTest, AllTwelveResultsAgree) {
  const std::string& model = GetParam();
  std::vector<Result> results;
  std::vector<Tensor> first_inputs;
  for (const char* framework : kRoutes) {
    const std::string stem = std::string(kDir) + framework + "_" + model;
    Expected<io::SafetensorsReader> golden =
        io::SafetensorsReader::Open(stem + ".golden.safetensors");
    ASSERT_TRUE(golden.has_value()) << golden.status().ToString();
    Expected<Graph> graph = LoadGraph(stem);
    ASSERT_TRUE(graph.has_value()) << graph.status().ToString();
    Expected<Executor> executor = Executor::Create(*std::move(graph));
    ASSERT_TRUE(executor.has_value()) << executor.status().ToString();

    std::vector<Tensor> inputs;
    for (std::size_t i = 0; i < executor->graph().inputs.size(); ++i) {
      Expected<Tensor> t = golden->Get("input." + std::to_string(i));
      ASSERT_TRUE(t.has_value()) << t.status().ToString();
      inputs.push_back(*t);
    }
    // The comparison only means something if every framework saw the same data.
    if (first_inputs.empty()) {
      first_inputs = inputs;
    } else {
      ASSERT_EQ(inputs.size(), first_inputs.size()) << framework;
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        ASSERT_EQ(inputs[i].shape(), first_inputs[i].shape()) << framework << " input " << i;
        EXPECT_EQ(MaxAbsDiff(inputs[i], first_inputs[i]), 0.0f) << framework << " input " << i;
      }
    }

    Result want{framework, {}};
    for (std::size_t i = 0; i < executor->graph().outputs.size(); ++i) {
      Expected<Tensor> t = golden->Get("output." + std::to_string(i));
      ASSERT_TRUE(t.has_value()) << t.status().ToString();
      want.outputs.push_back(*t);
    }
    Expected<std::vector<Tensor>> got = executor->Run(inputs);
    ASSERT_TRUE(got.has_value()) << framework << ": " << got.status().ToString();
    results.push_back(std::move(want));
    results.push_back({std::string("rml <- ") + framework, *std::move(got)});
  }

  for (std::size_t a = 0; a < results.size(); ++a) {
    for (std::size_t b = a + 1; b < results.size(); ++b) {
      ASSERT_EQ(results[a].outputs.size(), results[b].outputs.size());
      for (std::size_t o = 0; o < results[a].outputs.size(); ++o) {
        const Tensor& x = results[a].outputs[o];
        const Tensor& y = results[b].outputs[o];
        ASSERT_EQ(x.shape(), y.shape()) << results[a].name << " vs " << results[b].name;
        ASSERT_EQ(x.dtype(), y.dtype()) << results[a].name << " vs " << results[b].name;
        EXPECT_LE(MaxAbsDiff(x, y), kTol)
            << model << " output " << o << ": " << results[a].name << " vs " << results[b].name;
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Zoo, CrossFrameworkTest, testing::ValuesIn(Models()),
                         [](const testing::TestParamInfo<std::string>& p) { return p.param; });

TEST(CrossFrameworkModelsTest, EveryFixtureHasAllSixRoutes) {
  std::set<std::string> models;
  for (const auto& entry : std::filesystem::directory_iterator(kDir)) {
    if (entry.path().extension() != ".json") continue;
    models.insert(ModelOf(entry.path().stem().string()));
  }
  const std::vector<std::string> complete = Models();
  for (const std::string& model : models) {
    EXPECT_NE(std::find(complete.begin(), complete.end(), model), complete.end())
        << model << " is missing a route";
  }
  EXPECT_GE(complete.size(), 19u);
}

}  // namespace
}  // namespace rml::graph

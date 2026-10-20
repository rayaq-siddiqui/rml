// Runs the zoo models exported by tools/make_graph_fixtures.py and compares
// rml's outputs with the outputs the source framework computed.

#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"
#include "rml/io/safetensors.h"

namespace rml::graph {
namespace {

constexpr char kDir[] = "rml/graph/testdata/";
constexpr float kTol = 1e-5f;

class GoldenTest : public testing::TestWithParam<std::string> {};

TEST_P(GoldenTest, MatchesTheFramework) {
  const std::string stem = std::string(kDir) + GetParam();
  Expected<Graph> graph = LoadGraph(stem);
  ASSERT_TRUE(graph.has_value()) << graph.status().ToString();
  Expected<Executor> executor = Executor::Create(*std::move(graph));
  ASSERT_TRUE(executor.has_value()) << executor.status().ToString();
  Expected<io::SafetensorsReader> golden =
      io::SafetensorsReader::Open(stem + ".golden.safetensors");
  ASSERT_TRUE(golden.has_value()) << golden.status().ToString();

  std::vector<Tensor> inputs;
  for (std::size_t i = 0; i < executor->graph().inputs.size(); ++i) {
    Expected<Tensor> t = golden->Get("input." + std::to_string(i));
    ASSERT_TRUE(t.has_value()) << t.status().ToString();
    inputs.push_back(*t);
  }
  Expected<std::vector<Tensor>> outputs = executor->Run(inputs);
  ASSERT_TRUE(outputs.has_value()) << outputs.status().ToString();
  ASSERT_EQ(outputs->size(), executor->graph().outputs.size());
  for (std::size_t i = 0; i < outputs->size(); ++i) {
    Expected<Tensor> want = golden->Get("output." + std::to_string(i));
    ASSERT_TRUE(want.has_value()) << want.status().ToString();
    const Tensor& got = (*outputs)[i];
    ASSERT_EQ(got.shape(), want->shape());
    for (std::int64_t j = 0; j < got.numel(); ++j) {
      EXPECT_NEAR(got.data<float>()[j], want->data<float>()[j], kTol)
          << "output " << i << " element " << j;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Torch, GoldenTest,
                         testing::Values("torch_mlp", "torch_cnn", "torch_transformer_block",
                                         "torch_layernorm_gelu"));

INSTANTIATE_TEST_SUITE_P(Jax, GoldenTest,
                         testing::Values("jax_mlp", "jax_cnn", "jax_transformer_block",
                                         "jax_layernorm_gelu"));

INSTANTIATE_TEST_SUITE_P(TensorFlow, GoldenTest,
                         testing::Values("tf_mlp", "tf_cnn", "tf_transformer_block",
                                         "tf_layernorm_gelu"));

}  // namespace
}  // namespace rml::graph

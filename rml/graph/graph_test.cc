#include "rml/graph/graph.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/safetensors.h"

namespace rml::graph {
namespace {

constexpr char kHeader[] = R"("format": "rml-graph", "version": 1, )";

std::string WithHeader(const std::string& body) { return "{" + std::string(kHeader) + body + "}"; }

TEST(ParseGraphTest, ParsesValuesConstantsAndNodes) {
  const Expected<Graph> g = ParseGraph(WithHeader(R"(
    "producer": "test",
    "values": [{"name": "x", "dtype": "f32", "shape": [2, 3]},
               {"name": "c", "dtype": "f32", "shape": [3]},
               {"name": "y", "dtype": "f32", "shape": [2, 3]}],
    "inputs": [0], "outputs": [2],
    "constants": [{"value": 1, "data": [1, 2, 3]}],
    "nodes": [{"op": "add", "inputs": [0, 1], "outputs": [2]}])"),
                                       nullptr);
  ASSERT_TRUE(g.has_value()) << g.status().ToString();
  EXPECT_EQ(g->producer, "test");
  ASSERT_EQ(g->values.size(), 3u);
  EXPECT_EQ(g->values[0].name, "x");
  EXPECT_EQ(g->values[0].shape, (Shape{2, 3}));
  ASSERT_EQ(g->constants.size(), 1u);
  EXPECT_EQ(g->constants[0].first, 1);
  EXPECT_FLOAT_EQ(g->constants[0].second.At<float>({2}), 3.0f);
  ASSERT_EQ(g->nodes.size(), 1u);
  EXPECT_EQ(g->nodes[0].op, "add");
  EXPECT_TRUE(g->nodes[0].attrs.is_object());
}

TEST(ParseGraphTest, NamesUnnamedValuesById) {
  const Expected<Graph> g = ParseGraph(
      WithHeader(R"("values": [{"dtype": "i32", "shape": []}], "inputs": [0], "outputs": [0],
                    "nodes": [])"),
      nullptr);
  ASSERT_TRUE(g.has_value()) << g.status().ToString();
  EXPECT_EQ(g->values[0].name, "v0");
  EXPECT_EQ(g->values[0].dtype, DType::kI32);
}

// nlohmann::json copies nested values by recursion, so this used to overflow
// the stack.
TEST(ParseGraphTest, RejectsDeepNesting) {
  const std::string deep = std::string(1 << 20, '[') + std::string(1 << 20, ']');
  const Expected<Graph> g = ParseGraph(
      WithHeader(R"("values": [{"dtype": "f32", "shape": [1]}, {"dtype": "f32", "shape": [1]}],
                    "inputs": [0], "outputs": [1],
                    "nodes": [{"op": "neg", "inputs": [0], "outputs": [1], "attrs": {"a": )" +
                 deep + "}}]"),
      nullptr);
  EXPECT_EQ(g.status().code(), StatusCode::kInvalidArgument);
}

struct BadCase {
  const char* name;
  const char* json;
};

class ParseGraphErrorTest : public testing::TestWithParam<BadCase> {};

TEST_P(ParseGraphErrorTest, Rejects) {
  const Expected<Graph> g = ParseGraph(GetParam().json, nullptr);
  EXPECT_FALSE(g.has_value());
}

INSTANTIATE_TEST_SUITE_P(
    Cases, ParseGraphErrorTest,
    testing::Values(
        BadCase{"NotJson", "{"},
        BadCase{"WrongFormat",
                R"({"format": "onnx", "version": 1, "values": [], "inputs": [], "outputs": [],
                    "nodes": []})"},
        BadCase{"WrongVersion",
                R"({"format": "rml-graph", "version": 2, "values": [], "inputs": [],
                    "outputs": [], "nodes": []})"},
        BadCase{"MissingNodes",
                R"({"format": "rml-graph", "version": 1, "values": [], "inputs": [],
                    "outputs": []})"},
        BadCase{"BadDType",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f64", "shape": [2]}], "inputs": [0], "outputs": [0],
                    "nodes": []})"},
        BadCase{"NegativeDim",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f32", "shape": [-1]}], "inputs": [0], "outputs": [0],
                    "nodes": []})"},
        BadCase{"RankNine",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f32", "shape": [1,1,1,1,1,1,1,1,1]}],
                    "inputs": [0], "outputs": [0], "nodes": []})"},
        BadCase{"HugeEmptyShape",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f32", "shape": [0, 1099511627776, 1099511627776]}],
                    "inputs": [0], "outputs": [0], "nodes": []})"},
        BadCase{"IdOutOfRange",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f32", "shape": [2]}], "inputs": [1], "outputs": [0],
                    "nodes": []})"},
        BadCase{"DefinedTwice",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f32", "shape": [2]}], "inputs": [0], "outputs": [0],
                    "nodes": [{"op": "neg", "inputs": [0], "outputs": [0]}]})"},
        BadCase{"ReadBeforeDefined",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f32", "shape": [2]}, {"dtype": "f32", "shape": [2]},
                               {"dtype": "f32", "shape": [2]}],
                    "inputs": [0], "outputs": [2],
                    "nodes": [{"op": "add", "inputs": [0, 2], "outputs": [1]},
                              {"op": "neg", "inputs": [1], "outputs": [2]}]})"},
        BadCase{"OutputNeverDefined",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f32", "shape": [2]}, {"dtype": "f32", "shape": [2]}],
                    "inputs": [0], "outputs": [1], "nodes": []})"},
        BadCase{"InlineDataWrongCount",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f32", "shape": [2]}], "inputs": [], "outputs": [0],
                    "constants": [{"value": 0, "data": [1, 2, 3]}], "nodes": []})"},
        BadCase{"FractionalI32Data",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "i32", "shape": [1]}], "inputs": [], "outputs": [0],
                    "constants": [{"value": 0, "data": [1.5]}], "nodes": []})"},
        BadCase{"TensorWithoutWeights",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f32", "shape": [2]}], "inputs": [], "outputs": [0],
                    "constants": [{"value": 0, "tensor": "w"}], "nodes": []})"},
        BadCase{"NodeWithoutOp",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f32", "shape": [2]}, {"dtype": "f32", "shape": [2]}],
                    "inputs": [0], "outputs": [1],
                    "nodes": [{"inputs": [0], "outputs": [1]}]})"},
        BadCase{"AttrsNotObject",
                R"({"format": "rml-graph", "version": 1,
                    "values": [{"dtype": "f32", "shape": [2]}, {"dtype": "f32", "shape": [2]}],
                    "inputs": [0], "outputs": [1],
                    "nodes": [{"op": "neg", "inputs": [0], "outputs": [1], "attrs": []}]})"}),
    [](const testing::TestParamInfo<BadCase>& p) { return p.param.name; });

class LoadGraphTest : public testing::Test {
 protected:
  void SetUp() override {
    dir_ = std::filesystem::path(testing::TempDir()) / "load_graph_test";
    std::filesystem::create_directories(dir_);
  }

  void WriteJson(const std::string& stem, const std::string& text) {
    std::ofstream out(dir_ / (stem + ".json"));
    out << text;
  }

  std::string Stem(const std::string& stem) const { return (dir_ / stem).string(); }

  std::filesystem::path dir_;
};

TEST_F(LoadGraphTest, BindsConstantsToTheWeightsFile) {
  const Tensor w = Tensor::FromValues(Shape{2}, {4.0f, 5.0f});
  ASSERT_TRUE(io::WriteSafetensors(Stem("weights") + ".safetensors", {{"w", w}}).ok());
  WriteJson("weights", WithHeader(R"(
    "values": [{"dtype": "f32", "shape": [2]}], "inputs": [], "outputs": [0],
    "constants": [{"value": 0, "tensor": "w"}], "nodes": [])"));
  const Expected<Graph> g = LoadGraph(Stem("weights"));
  ASSERT_TRUE(g.has_value()) << g.status().ToString();
  ASSERT_EQ(g->constants.size(), 1u);
  EXPECT_FLOAT_EQ(g->constants[0].second.At<float>({1}), 5.0f);
}

TEST_F(LoadGraphTest, RejectsAConstantWhoseStoredShapeDiffers) {
  const Tensor w = Tensor::FromValues(Shape{3}, {1.0f, 2.0f, 3.0f});
  ASSERT_TRUE(io::WriteSafetensors(Stem("mismatch") + ".safetensors", {{"w", w}}).ok());
  WriteJson("mismatch", WithHeader(R"(
    "values": [{"dtype": "f32", "shape": [2]}], "inputs": [], "outputs": [0],
    "constants": [{"value": 0, "tensor": "w"}], "nodes": [])"));
  const Expected<Graph> g = LoadGraph(Stem("mismatch"));
  ASSERT_FALSE(g.has_value());
  EXPECT_NE(g.status().message().find("recorded as f32 [2]"), std::string::npos)
      << g.status().message();
}

TEST_F(LoadGraphTest, RejectsAMissingTensor) {
  const Tensor w = Tensor::FromValues(Shape{2}, {1.0f, 2.0f});
  ASSERT_TRUE(io::WriteSafetensors(Stem("missing") + ".safetensors", {{"w", w}}).ok());
  WriteJson("missing", WithHeader(R"(
    "values": [{"dtype": "f32", "shape": [2]}], "inputs": [], "outputs": [0],
    "constants": [{"value": 0, "tensor": "other"}], "nodes": [])"));
  const Expected<Graph> g = LoadGraph(Stem("missing"));
  ASSERT_FALSE(g.has_value());
  EXPECT_EQ(g.status().code(), StatusCode::kNotFound);
}

TEST_F(LoadGraphTest, ReportsAMissingFile) {
  const Expected<Graph> g = LoadGraph(Stem("does_not_exist"));
  ASSERT_FALSE(g.has_value());
  EXPECT_EQ(g.status().code(), StatusCode::kIoError);
}

}  // namespace
}  // namespace rml::graph

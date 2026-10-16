#include "rml/io/safetensors_model.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/safetensors.h"

namespace rml::io {
namespace {

namespace fs = std::filesystem;

fs::path TempDir(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  const fs::path path = fs::path(dir ? dir : "/tmp") / name;
  fs::create_directories(path);
  return path;
}

void WriteText(const fs::path& path, const std::string& text) { std::ofstream(path) << text; }

const Tensor kA = Tensor::FromValues(Shape{2}, {1, 2});
const Tensor kB = Tensor::FromValues(Shape{1, 3}, {3, 4, 5});
const Tensor kC = Tensor::FromValues(Shape{1}, {6});

fs::path WriteSharded(const std::string& name) {
  const fs::path dir = TempDir(name);
  EXPECT_TRUE(
      WriteSafetensors((dir / "model-00001-of-00002.safetensors").string(), {{"a", kA}, {"b", kB}})
          .ok());
  EXPECT_TRUE(
      WriteSafetensors((dir / "model-00002-of-00002.safetensors").string(), {{"c", kC}}).ok());
  WriteText(dir / "model.safetensors.index.json",
            R"({"metadata": {"total_size": 24}, "weight_map": {
                 "a": "model-00001-of-00002.safetensors",
                 "b": "model-00001-of-00002.safetensors",
                 "c": "model-00002-of-00002.safetensors"}})");
  return dir;
}

TEST(SafetensorsModelTest, OpensAShardedDirectory) {
  const Expected<SafetensorsModel> model = SafetensorsModel::Open(WriteSharded("sharded").string());
  ASSERT_TRUE(model.has_value()) << model.status().message();
  EXPECT_EQ(model->num_shards(), 2u);
  EXPECT_EQ(model->names(), (std::vector<std::string>{"a", "b", "c"}));
  EXPECT_TRUE(AllClose(*model->Get("b"), kB));
  EXPECT_TRUE(AllClose(*model->Get("c"), kC));
  EXPECT_EQ(model->Get("d").status().code(), StatusCode::kNotFound);
}

TEST(SafetensorsModelTest, OpensTheIndexFileDirectly) {
  const fs::path dir = WriteSharded("index_file");
  const Expected<SafetensorsModel> model =
      SafetensorsModel::Open((dir / "model.safetensors.index.json").string());
  ASSERT_TRUE(model.has_value());
  EXPECT_TRUE(AllClose(*model->Get("a"), kA));
}

TEST(SafetensorsModelTest, OpensASingleFileOrItsDirectory) {
  const fs::path dir = TempDir("single");
  ASSERT_TRUE(WriteSafetensors((dir / "model.safetensors").string(), {{"a", kA}}).ok());
  for (const fs::path& path : {dir, dir / "model.safetensors"}) {
    const Expected<SafetensorsModel> model = SafetensorsModel::Open(path.string());
    ASSERT_TRUE(model.has_value());
    EXPECT_EQ(model->num_shards(), 1u);
    EXPECT_TRUE(AllClose(*model->Get("a"), kA));
  }
}

TEST(SafetensorsModelTest, RejectsAnIndexThatDisagreesWithItsShards) {
  const fs::path dir = WriteSharded("bad_index");
  WriteText(dir / "model.safetensors.index.json",
            R"({"weight_map": {"c": "model-00001-of-00002.safetensors"}})");
  EXPECT_EQ(SafetensorsModel::Open(dir.string()).status().code(), StatusCode::kInvalidArgument);
  WriteText(dir / "model.safetensors.index.json", R"({"weight_map": {"a": "../escape"}})");
  EXPECT_EQ(SafetensorsModel::Open(dir.string()).status().code(), StatusCode::kInvalidArgument);
  WriteText(dir / "model.safetensors.index.json", "not json");
  EXPECT_EQ(SafetensorsModel::Open(dir.string()).status().code(), StatusCode::kInvalidArgument);
}

TEST(SafetensorsModelTest, MissingShardIsAnError) {
  const fs::path dir = WriteSharded("missing_shard");
  fs::remove(dir / "model-00002-of-00002.safetensors");
  EXPECT_FALSE(SafetensorsModel::Open(dir.string()).has_value());
}

}  // namespace
}  // namespace rml::io

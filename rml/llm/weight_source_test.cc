#include "rml/llm/weight_source.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/gguf.h"
#include "rml/io/safetensors.h"
#include "rml/io/safetensors_model.h"
#include "rml/llm/kernels.h"

namespace rml::llm {
namespace {

std::string TempPath(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return std::string(dir != nullptr ? dir : "/tmp") + "/" + name;
}

Tensor Counting(const Shape& shape, float start) {
  Tensor t = Tensor::Empty(shape);
  float* data = t.data<float>();
  for (std::int64_t i = 0; i < t.numel(); ++i) {
    data[i] = start + static_cast<float>(i);
  }
  return t;
}

std::vector<float> Row(const WeightMatrix& w, std::int64_t r) {
  std::vector<float> row(static_cast<std::size_t>(w.cols));
  DequantizeRow(w, r, row);
  return row;
}

TEST(WeightSourceTest, GgufMatricesVectorsAndExperts) {
  const std::string path = TempPath("weights.gguf");
  const std::vector<std::pair<std::string, Tensor>> tensors = {
      {"blk.0.attn_q.weight", Counting({3, 4}, 0).To(DType::kF16)},
      {"blk.0.attn_norm.weight", Counting({4}, 10).To(DType::kBF16)},
      {"blk.1.ffn_up_exps.weight", Counting({2, 3, 4}, 100)},
  };
  ASSERT_TRUE(io::WriteGguf(path, {}, tensors).ok());
  Expected<io::GgufReader> reader = io::GgufReader::Open(path);
  ASSERT_TRUE(reader.has_value());
  const WeightSource source = WeightSource::FromGguf(*std::move(reader));
  EXPECT_TRUE(source.is_gguf());
  EXPECT_TRUE(source.Contains("blk.0.attn_q.weight"));
  EXPECT_FALSE(source.Contains("blk.0.attn_k.weight"));

  Expected<WeightMatrix> q = source.Matrix("blk.0.attn_q.weight", 3, 4);
  ASSERT_TRUE(q.has_value()) << q.status().message();
  EXPECT_EQ(Row(*q, 2), (std::vector<float>{8, 9, 10, 11}));
  EXPECT_EQ(source.Matrix("blk.0.attn_q.weight", 4, 3).status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(source.Matrix("missing", 1, 1).status().code(), StatusCode::kNotFound);

  Expected<std::vector<float>> norm = source.Vector("blk.0.attn_norm.weight", 4);
  ASSERT_TRUE(norm.has_value());
  EXPECT_EQ(*norm, (std::vector<float>{10, 11, 12, 13}));

  Expected<WeightMatrix> expert = source.ExpertMatrix(1, FfnPart::kUp, 1, 3, 4);
  ASSERT_TRUE(expert.has_value()) << expert.status().message();
  EXPECT_EQ(expert->rows, 3);
  EXPECT_EQ(Row(*expert, 0), (std::vector<float>{112, 113, 114, 115}));
  EXPECT_EQ(source.ExpertMatrix(1, FfnPart::kUp, 2, 3, 4).status().code(),
            StatusCode::kInvalidArgument);
}

TEST(WeightSourceTest, SafetensorsReadsThroughHuggingFaceNames) {
  const std::string path = TempPath("model.safetensors");
  const io::NamedTensors tensors = {
      {"model.embed_tokens.weight", Counting({5, 4}, 0).To(DType::kBF16)},
      {"model.layers.0.self_attn.k_proj.bias", Counting({2}, 7)},
      {"model.layers.0.mlp.gate.weight", Counting({2, 4}, 0)},
      {"model.layers.0.mlp.experts.1.down_proj.weight", Counting({4, 3}, 50)},
      {"model.layers.0.block_sparse_moe.experts.0.w3.weight", Counting({3, 4}, 0)},
  };
  ASSERT_TRUE(io::WriteSafetensors(path, tensors).ok());
  Expected<io::SafetensorsModel> model = io::SafetensorsModel::Open(path);
  ASSERT_TRUE(model.has_value());
  const WeightSource qwen = WeightSource::FromSafetensors(*model, "qwen3_moe");
  EXPECT_FALSE(qwen.is_gguf());
  EXPECT_EQ(qwen.FileName("output.weight"), "lm_head.weight");
  EXPECT_EQ(qwen.FileName("blk.12.ffn_norm.weight"),
            "model.layers.12.post_attention_layernorm.weight");
  EXPECT_TRUE(qwen.Contains("blk.0.ffn_gate_inp.weight"));

  Expected<WeightMatrix> embed = qwen.Matrix("token_embd.weight", 5, 4);
  ASSERT_TRUE(embed.has_value()) << embed.status().message();
  EXPECT_EQ(Row(*embed, 4), (std::vector<float>{16, 17, 18, 19}));
  Expected<std::vector<float>> bias = qwen.Vector("blk.0.attn_k.bias", 2);
  ASSERT_TRUE(bias.has_value());
  EXPECT_EQ(*bias, (std::vector<float>{7, 8}));
  Expected<WeightMatrix> down = qwen.ExpertMatrix(0, FfnPart::kDown, 1, 4, 3);
  ASSERT_TRUE(down.has_value()) << down.status().message();
  EXPECT_EQ(Row(*down, 1), (std::vector<float>{53, 54, 55}));

  const WeightSource mixtral = WeightSource::FromSafetensors(*std::move(model), "mixtral");
  EXPECT_EQ(mixtral.FileName("blk.0.ffn_gate_inp.weight"),
            "model.layers.0.block_sparse_moe.gate.weight");
  EXPECT_TRUE(mixtral.ExpertMatrix(0, FfnPart::kUp, 0, 3, 4).has_value());
  EXPECT_EQ(mixtral.ExpertMatrix(0, FfnPart::kGate, 0, 3, 4).status().code(),
            StatusCode::kNotFound);
}

// Files from writers that do not pad the header start their data at any byte.
TEST(WeightSourceTest, MisalignedSafetensorsWeightsStayAlive) {
  std::string header = R"({"lm_head.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
                       R"("model.norm.weight":{"dtype":"F32","shape":[3],"data_offsets":[24,36]}})";
  while (header.size() % 4 != 1) header += ' ';
  const std::string path = TempPath("misaligned.safetensors");
  {
    std::ofstream out(path, std::ios::binary);
    const std::uint64_t length = header.size();
    out.write(reinterpret_cast<const char*>(&length), sizeof(length));
    out << header;
    for (int i = 0; i < 9; ++i) {
      const float value = static_cast<float>(i);
      out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    }
  }
  Expected<io::SafetensorsModel> model = io::SafetensorsModel::Open(path);
  ASSERT_TRUE(model.has_value()) << model.status().message();
  const WeightSource source = WeightSource::FromSafetensors(*std::move(model), "llama");
  Expected<WeightMatrix> output = source.Matrix("output.weight", 2, 3);
  ASSERT_TRUE(output.has_value()) << output.status().message();
  EXPECT_EQ(Row(*output, 1), (std::vector<float>{3, 4, 5}));
  Expected<std::vector<float>> norm = source.Vector("output_norm.weight", 3);
  ASSERT_TRUE(norm.has_value()) << norm.status().message();
  EXPECT_EQ(*norm, (std::vector<float>{6, 7, 8}));
}

}  // namespace
}  // namespace rml::llm

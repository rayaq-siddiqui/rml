#include "rml/llm/config.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/io/gguf.h"
#include "rml/llm/kernels.h"
#include "rml/quant/ggml_type.h"

namespace rml::llm {
namespace {

using io::GgufMetadata;
using io::GgufValue;
using quant::GgmlType;

TEST(ConfigTest, ParsesSmolLm2) {
  Expected<ModelConfig> config = LoadHfConfig("rml/llm/testdata/smollm2_135m.config.json");
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->architecture, "llama");
  EXPECT_EQ(config->vocab_size, 49152);
  EXPECT_EQ(config->hidden_size, 576);
  EXPECT_EQ(config->intermediate_size, 1536);
  EXPECT_EQ(config->num_layers, 30);
  EXPECT_EQ(config->num_heads, 9);
  EXPECT_EQ(config->num_kv_heads, 3);
  EXPECT_EQ(config->head_dim, 64);
  EXPECT_EQ(config->max_position, 8192);
  EXPECT_FLOAT_EQ(config->rms_norm_eps, 1e-5f);
  EXPECT_FLOAT_EQ(config->rope_theta, 100000.0f);
  EXPECT_EQ(config->rope_scaling.type, RopeScalingType::kNone);
  EXPECT_TRUE(config->tie_word_embeddings);
  EXPECT_FALSE(config->attention_bias);
  EXPECT_FALSE(config->qk_norm);
  EXPECT_FALSE(config->sliding_window.has_value());
  EXPECT_FALSE(config->is_moe());
  EXPECT_EQ(config->bos_token_id, 0);
  EXPECT_EQ(config->eos_token_ids, std::vector<std::int64_t>{0});
  EXPECT_EQ(ParameterCount(*config), 134'515'008);
}

TEST(ConfigTest, ParsesLlama31RopeScaling) {
  Expected<ModelConfig> config = LoadHfConfig("rml/llm/testdata/llama31_8b.config.json");
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->head_dim, 128);
  EXPECT_FALSE(config->tie_word_embeddings);
  EXPECT_FLOAT_EQ(config->rope_theta, 500000.0f);
  EXPECT_EQ(config->rope_scaling.type, RopeScalingType::kLlama3);
  EXPECT_FLOAT_EQ(config->rope_scaling.factor, 8.0f);
  EXPECT_FLOAT_EQ(config->rope_scaling.low_freq_factor, 1.0f);
  EXPECT_FLOAT_EQ(config->rope_scaling.high_freq_factor, 4.0f);
  EXPECT_EQ(config->rope_scaling.original_max_position, 8192);
  EXPECT_EQ(config->eos_token_ids, (std::vector<std::int64_t>{128001, 128008, 128009}));
  EXPECT_EQ(ParameterCount(*config), 8'030'261'248);
}

TEST(ConfigTest, Qwen2HasQkvBiasAndIgnoresUnusedWindow) {
  Expected<ModelConfig> config = ParseHfConfig(R"({
    "model_type": "qwen2", "hidden_act": "silu", "vocab_size": 151936, "hidden_size": 896,
    "intermediate_size": 4864, "num_hidden_layers": 24, "num_attention_heads": 14,
    "num_key_value_heads": 2, "max_position_embeddings": 32768, "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0, "sliding_window": 32768, "use_sliding_window": false,
    "max_window_layers": 21, "tie_word_embeddings": true, "bos_token_id": 151643,
    "eos_token_id": 151645})");
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_TRUE(config->attention_bias);
  EXPECT_FALSE(config->qk_norm);
  EXPECT_FALSE(config->sliding_window.has_value());
  EXPECT_EQ(ParameterCount(*config), 494'032'768);
}

TEST(ConfigTest, Qwen3HasQkNormAndExplicitHeadDim) {
  Expected<ModelConfig> config = ParseHfConfig(R"({
    "model_type": "qwen3", "vocab_size": 151936, "hidden_size": 1024, "head_dim": 128,
    "intermediate_size": 3072, "num_hidden_layers": 28, "num_attention_heads": 16,
    "num_key_value_heads": 8, "max_position_embeddings": 40960, "rms_norm_eps": 1e-06,
    "rope_theta": 1000000, "rope_scaling": null, "attention_bias": false,
    "tie_word_embeddings": true, "sliding_window": null, "use_sliding_window": false})");
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->head_dim, 128);
  EXPECT_EQ(config->q_size(), 2048);
  EXPECT_TRUE(config->qk_norm);
  EXPECT_FALSE(config->attention_bias);
  EXPECT_EQ(ParameterCount(*config), 596'049'920);
}

TEST(ConfigTest, MistralSlidingWindow) {
  Expected<ModelConfig> config = ParseHfConfig(R"({
    "model_type": "mistral", "vocab_size": 32000, "hidden_size": 4096,
    "intermediate_size": 14336, "num_hidden_layers": 32, "num_attention_heads": 32,
    "num_key_value_heads": 8, "max_position_embeddings": 32768, "rope_theta": 10000.0,
    "sliding_window": 4096})");
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->sliding_window, 4096);
}

TEST(ConfigTest, MixtralExperts) {
  Expected<ModelConfig> config = ParseHfConfig(R"({
    "model_type": "mixtral", "vocab_size": 32000, "hidden_size": 4096,
    "intermediate_size": 14336, "num_hidden_layers": 32, "num_attention_heads": 32,
    "num_key_value_heads": 8, "max_position_embeddings": 32768, "rope_theta": 1e6,
    "sliding_window": null, "num_local_experts": 8, "num_experts_per_tok": 2})");
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_TRUE(config->is_moe());
  EXPECT_EQ(config->num_experts, 8);
  EXPECT_EQ(config->num_experts_per_token, 2);
  EXPECT_TRUE(config->normalize_expert_weights);
  EXPECT_FLOAT_EQ(config->rms_norm_eps, 1e-5f);
  EXPECT_EQ(ParameterCount(*config), 46'702'792'704);
}

TEST(ConfigTest, Qwen3MoeUsesExpertWidth) {
  Expected<ModelConfig> config = ParseHfConfig(R"({
    "model_type": "qwen3_moe", "vocab_size": 151936, "hidden_size": 2048, "head_dim": 128,
    "intermediate_size": 6144, "moe_intermediate_size": 768, "num_hidden_layers": 48,
    "num_attention_heads": 32, "num_key_value_heads": 4, "max_position_embeddings": 40960,
    "num_experts": 128, "num_experts_per_tok": 8, "norm_topk_prob": true,
    "decoder_sparse_step": 1, "mlp_only_layers": []})");
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->intermediate_size, 768);
  EXPECT_EQ(config->num_experts, 128);
  EXPECT_TRUE(config->qk_norm);
  EXPECT_TRUE(config->normalize_expert_weights);
}

TEST(ConfigTest, OlmoeNormsSpanEveryHead) {
  Expected<ModelConfig> config = ParseHfConfig(R"({
    "model_type": "olmoe", "vocab_size": 50304, "hidden_size": 2048, "intermediate_size": 1024,
    "num_hidden_layers": 16, "num_attention_heads": 16, "num_key_value_heads": 16,
    "max_position_embeddings": 4096, "rope_theta": 10000.0, "num_experts": 64,
    "num_experts_per_tok": 8, "norm_topk_prob": false, "clip_qkv": null,
    "tie_word_embeddings": false, "bos_token_id": null, "eos_token_id": 50279})");
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->intermediate_size, 1024);
  EXPECT_EQ(config->num_experts, 64);
  EXPECT_EQ(config->num_experts_per_token, 8);
  EXPECT_FALSE(config->normalize_expert_weights);
  EXPECT_TRUE(config->qk_norm);
  EXPECT_TRUE(config->qk_norm_whole);
  EXPECT_FLOAT_EQ(config->rms_norm_eps, 1e-5f);
  // OLMoE-1B-7B: 6.9 billion parameters, 1.3 billion of them active.
  EXPECT_EQ(ParameterCount(*config), 6'919'161'856);

  EXPECT_EQ(ParseHfConfig(R"({
    "model_type": "olmoe", "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
    "num_hidden_layers": 2, "num_attention_heads": 4, "max_position_embeddings": 64,
    "num_experts": 4, "num_experts_per_tok": 2, "clip_qkv": 8.0})")
                .status()
                .code(),
            StatusCode::kUnsupported);
}

TEST(ConfigTest, Gemma3) {
  Expected<ModelConfig> config = ParseHfConfig(R"({
    "model_type": "gemma3_text", "vocab_size": 262144, "hidden_size": 1152, "head_dim": 256,
    "intermediate_size": 6912, "num_hidden_layers": 26, "num_attention_heads": 4,
    "num_key_value_heads": 1, "max_position_embeddings": 32768, "rope_theta": 1000000.0,
    "rope_local_base_freq": 10000.0, "query_pre_attn_scalar": 256, "sliding_window": 512,
    "sliding_window_pattern": 6, "hidden_activation": "gelu_pytorch_tanh",
    "final_logit_softcapping": null, "attn_logit_softcapping": null})");
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->activation, GluActivation::kGeluTanh);
  EXPECT_TRUE(config->sandwich_norms);
  EXPECT_TRUE(config->qk_norm);
  EXPECT_TRUE(config->tie_word_embeddings);
  EXPECT_FLOAT_EQ(config->embedding_scale, std::sqrt(1152.0f));
  EXPECT_FLOAT_EQ(config->attention_scale.value_or(0.0f), 1.0f / 16.0f);
  EXPECT_FLOAT_EQ(config->rope_local_theta.value_or(0.0f), 10000.0f);
  ASSERT_EQ(config->sliding_layers.size(), 26u);
  for (std::int64_t l = 0; l < 26; ++l) {
    EXPECT_EQ(config->IsSlidingLayer(l), (l + 1) % 6 != 0) << l;
  }
  // The 1B checkpoint has about one billion parameters, a quarter of them in
  // the embedding.
  EXPECT_EQ(ParameterCount(*config), 999'885'952);
}

TEST(ConfigTest, Gemma3LayerTypesAndRopeParameters) {
  const std::string base = R"("model_type": "gemma3_text", "vocab_size": 10,
      "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 3,
      "num_attention_heads": 2, "max_position_embeddings": 64, "sliding_window": 4)";
  Expected<ModelConfig> config = ParseHfConfig("{" + base + R"(,
      "layer_types": ["full_attention", "sliding_attention", "full_attention"],
      "rope_parameters": {"full_attention": {"rope_type": "linear", "factor": 8.0,
                                             "rope_theta": 1e6},
                          "sliding_attention": {"rope_type": "default", "rope_theta": 5e3}}})");
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->sliding_layers, (std::vector<bool>{false, true, false}));
  EXPECT_FLOAT_EQ(config->rope_theta, 1e6f);
  EXPECT_EQ(config->rope_scaling.type, RopeScalingType::kLinear);
  EXPECT_FLOAT_EQ(config->rope_local_theta.value_or(0.0f), 5e3f);
  EXPECT_FLOAT_EQ(config->attention_scale.value_or(0.0f), 0.5f);

  const auto code = [&base](const std::string& extra) {
    return ParseHfConfig("{" + base + "," + extra + "}").status().code();
  };
  EXPECT_EQ(code(R"("final_logit_softcapping": 30.0)"), StatusCode::kUnsupported);
  EXPECT_EQ(code(R"("layer_types": ["full_attention"])"), StatusCode::kInvalidArgument);
  EXPECT_EQ(code(R"("layer_types": ["a", "b", "c"])"), StatusCode::kInvalidArgument);
  EXPECT_EQ(code(R"("sliding_window_pattern": 0)"), StatusCode::kInvalidArgument);
  EXPECT_EQ(code(R"("query_pre_attn_scalar": 0)"), StatusCode::kInvalidArgument);
}

TEST(ConfigTest, RopeParametersAndOtherScalings) {
  Expected<ModelConfig> config = ParseHfConfig(R"({
    "model_type": "llama", "vocab_size": 10, "hidden_size": 8, "intermediate_size": 16,
    "num_hidden_layers": 1, "num_attention_heads": 2, "max_position_embeddings": 64,
    "rope_parameters": {"rope_type": "yarn", "rope_theta": 20000, "factor": 4.0,
                        "original_max_position_embeddings": 16, "beta_fast": 16}})");
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_FLOAT_EQ(config->rope_theta, 20000.0f);
  EXPECT_EQ(config->rope_scaling.type, RopeScalingType::kYarn);
  EXPECT_FLOAT_EQ(config->rope_scaling.factor, 4.0f);
  EXPECT_FLOAT_EQ(config->rope_scaling.beta_fast, 16.0f);
  EXPECT_FLOAT_EQ(config->rope_scaling.beta_slow, 1.0f);
  EXPECT_EQ(config->rope_scaling.original_max_position, 16);
  EXPECT_EQ(config->num_kv_heads, 2);

  Expected<ModelConfig> linear = ParseHfConfig(R"({
    "model_type": "llama", "vocab_size": 10, "hidden_size": 8, "intermediate_size": 16,
    "num_hidden_layers": 1, "num_attention_heads": 2, "max_position_embeddings": 64,
    "rope_scaling": {"type": "linear", "factor": 2.0}})");
  ASSERT_TRUE(linear.has_value()) << linear.status().message();
  EXPECT_EQ(linear->rope_scaling.type, RopeScalingType::kLinear);
  EXPECT_EQ(linear->rope_scaling.original_max_position, 64);
}

TEST(ConfigTest, RejectsSizesNoModelHas) {
  const auto config = [](const std::string& type, const std::string& layers,
                         const std::string& hidden, const std::string& experts) {
    return ParseHfConfig(R"({"model_type": ")" + type + R"(", "vocab_size": 8, "hidden_size": )" +
                         hidden + R"(, "intermediate_size": 16, "num_hidden_layers": )" + layers +
                         R"(, "num_attention_heads": 2, "max_position_embeddings": 64,
                             "num_local_experts": )" +
                         experts + R"(, "num_experts_per_tok": 2})");
  };
  EXPECT_TRUE(config("mixtral", "2", "8", "8").has_value());
  EXPECT_TRUE(config("gemma3_text", "2", "8", "8").has_value());
  for (const char* layers : {"-1", "0", "4611686018427387904"}) {
    EXPECT_EQ(config("llama", layers, "8", "8").status().code(), StatusCode::kInvalidArgument);
    EXPECT_EQ(config("gemma3_text", layers, "8", "8").status().code(),
              StatusCode::kInvalidArgument);
  }
  EXPECT_EQ(config("llama", "2", "4611686018427387904", "8").status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(config("mixtral", "2", "8", "257").status().code(), StatusCode::kInvalidArgument);
}

TEST(ConfigTest, RejectsUnsupportedAndMalformed) {
  const std::string base = R"("vocab_size": 10, "hidden_size": 8, "intermediate_size": 16,
      "num_hidden_layers": 1, "num_attention_heads": 2, "max_position_embeddings": 64)";
  const auto code = [&base](const std::string& extra) {
    return ParseHfConfig("{" + base + ", " + extra + "}").status().code();
  };
  EXPECT_EQ(code(R"("model_type": "llama")"), StatusCode::kOk);
  EXPECT_EQ(code(R"("model_type": "gpt2")"), StatusCode::kUnsupported);
  EXPECT_EQ(code(R"("model_type": "llama", "hidden_act": "gelu")"), StatusCode::kUnsupported);
  EXPECT_EQ(code(R"("model_type": "llama", "mlp_bias": true)"), StatusCode::kUnsupported);
  EXPECT_EQ(code(R"("model_type": "llama", "rope_scaling": {"rope_type": "dynamic"})"),
            StatusCode::kUnsupported);
  EXPECT_EQ(code(R"("model_type": "qwen2", "use_sliding_window": true)"), StatusCode::kUnsupported);
  EXPECT_EQ(code(R"("model_type": "llama", "num_key_value_heads": 3)"),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(code(R"("model_type": "llama", "head_dim": 3)"), StatusCode::kInvalidArgument);
  EXPECT_EQ(code(R"("model_type": "llama", "eos_token_id": "x")"), StatusCode::kInvalidArgument);
  EXPECT_EQ(code(R"("model_type": "mixtral", "num_local_experts": 2, "num_experts_per_tok": 3)"),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(ParseHfConfig(R"({"model_type": "llama"})").status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(ParseHfConfig("not json").status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(LoadHfConfig("rml/llm/testdata/missing.json").status().code(), StatusCode::kNotFound);
}

// A GGUF with the metadata of a tiny model and placeholder tensors whose
// presence flips the switches GGUF has no key for.
class GgufConfigTest : public testing::Test {
 protected:
  io::GgufReader Write(const std::string& arch, GgufMetadata extra,
                       const std::vector<std::string>& tensor_names) {
    GgufMetadata metadata = {
        {"general.architecture", GgufValue::String(arch)},
        {arch + ".embedding_length", GgufValue::U32(8)},
        {arch + ".block_count", GgufValue::U32(2)},
        {arch + ".context_length", GgufValue::U32(64)},
        {arch + ".feed_forward_length", GgufValue::U32(16)},
        {arch + ".attention.head_count", GgufValue::U32(2)},
        {arch + ".attention.head_count_kv", GgufValue::U32(1)},
        {arch + ".attention.layer_norm_rms_epsilon", GgufValue::F32(1e-5f)},
        {arch + ".rope.freq_base", GgufValue::F32(500000.0f)},
        {"tokenizer.ggml.bos_token_id", GgufValue::U32(1)},
        {"tokenizer.ggml.eos_token_id", GgufValue::U32(2)},
    };
    for (auto& entry : extra) {
      const auto same_key = [&entry](const auto& e) { return e.first == entry.first; };
      const auto it = std::find_if(metadata.begin(), metadata.end(), same_key);
      if (it != metadata.end()) {
        *it = std::move(entry);
      } else {
        metadata.push_back(std::move(entry));
      }
    }
    std::vector<io::GgufTensorData> tensors;
    tensors.push_back({"token_embd.weight", Shape{10, 8}, GgmlType::kF32, Bytes(80)});
    for (const std::string& name : tensor_names) {
      tensors.push_back({name, Shape{8}, GgmlType::kF32, Bytes(8)});
    }
    const std::string path = std::string(std::getenv("TEST_TMPDIR")) + "/" + arch + ".gguf";
    const Status written = io::WriteGguf(path, metadata, tensors);
    EXPECT_TRUE(written.ok()) << written.message();
    Expected<io::GgufReader> reader = io::GgufReader::Open(path);
    EXPECT_TRUE(reader.has_value()) << reader.status().message();
    return *std::move(reader);
  }

 private:
  std::span<const std::byte> Bytes(std::size_t floats) const {
    return std::as_bytes(std::span<const float>(zeros_).first(floats));
  }

  std::vector<float> zeros_ = std::vector<float>(80);
};

TEST_F(GgufConfigTest, ReadsLlamaMetadata) {
  const io::GgufReader gguf = Write("llama", {}, {"rope_freqs.weight"});
  Expected<ModelConfig> config = ModelConfigFromGguf(gguf);
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->architecture, "llama");
  EXPECT_EQ(config->vocab_size, 10);
  EXPECT_EQ(config->hidden_size, 8);
  EXPECT_EQ(config->num_layers, 2);
  EXPECT_EQ(config->num_heads, 2);
  EXPECT_EQ(config->num_kv_heads, 1);
  EXPECT_EQ(config->head_dim, 4);
  EXPECT_EQ(config->intermediate_size, 16);
  EXPECT_EQ(config->max_position, 64);
  EXPECT_FLOAT_EQ(config->rms_norm_eps, 1e-5f);
  EXPECT_FLOAT_EQ(config->rope_theta, 500000.0f);
  EXPECT_EQ(config->rope_scaling.type, RopeScalingType::kFrequencyFactors);
  EXPECT_TRUE(config->tie_word_embeddings);
  EXPECT_FALSE(config->attention_bias);
  EXPECT_FALSE(config->qk_norm);
  EXPECT_EQ(config->bos_token_id, 1);
  EXPECT_EQ(config->eos_token_ids, std::vector<std::int64_t>{2});
}

TEST_F(GgufConfigTest, ReadsSwitchesOffTensorTable) {
  const io::GgufReader gguf =
      Write("qwen3", {{"qwen3.attention.key_length", GgufValue::U32(8)}},
            {"output.weight", "blk.0.attn_q.bias", "blk.0.attn_q_norm.weight"});
  Expected<ModelConfig> config = ModelConfigFromGguf(gguf);
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->architecture, "qwen3");
  EXPECT_EQ(config->head_dim, 8);
  EXPECT_FALSE(config->tie_word_embeddings);
  EXPECT_TRUE(config->attention_bias);
  EXPECT_TRUE(config->qk_norm);
  EXPECT_EQ(config->rope_scaling.type, RopeScalingType::kNone);
}

TEST_F(GgufConfigTest, ReadsExpertsAndScaling) {
  const io::GgufReader gguf =
      Write("qwen3moe",
            {{"qwen3moe.expert_count", GgufValue::U32(4)},
             {"qwen3moe.expert_used_count", GgufValue::U32(2)},
             {"qwen3moe.expert_feed_forward_length", GgufValue::U32(6)},
             {"qwen3moe.rope.scaling.type", GgufValue::String("yarn")},
             {"qwen3moe.rope.scaling.factor", GgufValue::F32(4.0f)},
             {"qwen3moe.rope.scaling.original_context_length", GgufValue::U32(32)},
             {"qwen3moe.attention.sliding_window", GgufValue::U32(16)}},
            {});
  Expected<ModelConfig> config = ModelConfigFromGguf(gguf);
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->architecture, "qwen3_moe");
  EXPECT_EQ(config->num_experts, 4);
  EXPECT_EQ(config->num_experts_per_token, 2);
  EXPECT_EQ(config->intermediate_size, 6);
  EXPECT_EQ(config->rope_scaling.type, RopeScalingType::kYarn);
  EXPECT_FLOAT_EQ(config->rope_scaling.factor, 4.0f);
  EXPECT_EQ(config->rope_scaling.original_max_position, 32);
  EXPECT_EQ(config->sliding_window, 16);
}

TEST_F(GgufConfigTest, ReadsOlmoeWholeNormsAndExpertWeights) {
  const GgufMetadata experts = {{"olmoe.expert_count", GgufValue::U32(4)},
                                {"olmoe.expert_used_count", GgufValue::U32(2)}};
  const io::GgufReader gguf = Write("olmoe", experts, {"blk.0.attn_q_norm.weight"});
  Expected<ModelConfig> config = ModelConfigFromGguf(gguf);
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->architecture, "olmoe");
  EXPECT_EQ(config->num_experts, 4);
  EXPECT_TRUE(config->qk_norm);
  EXPECT_TRUE(config->qk_norm_whole);
  EXPECT_FALSE(config->normalize_expert_weights);

  GgufMetadata normalized = experts;
  normalized.push_back({"olmoe.expert_weights_norm", GgufValue::U32(1)});
  const io::GgufReader renormalized = Write("olmoe", normalized, {});
  Expected<ModelConfig> renormalized_config = ModelConfigFromGguf(renormalized);
  ASSERT_TRUE(renormalized_config.has_value()) << renormalized_config.status().message();
  EXPECT_TRUE(renormalized_config->normalize_expert_weights);
  EXPECT_FALSE(renormalized_config->qk_norm);
}

TEST_F(GgufConfigTest, LlamaWithExpertsIsMixtral) {
  const io::GgufReader gguf = Write(
      "llama",
      {{"llama.expert_count", GgufValue::U32(8)}, {"llama.expert_used_count", GgufValue::U32(2)}},
      {"output.weight"});
  Expected<ModelConfig> config = ModelConfigFromGguf(gguf);
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->architecture, "mixtral");
  EXPECT_EQ(config->intermediate_size, 16);
}

TEST_F(GgufConfigTest, ReadsGemma3) {
  const io::GgufReader gguf = Write("gemma3",
                                    {{"gemma3.attention.sliding_window", GgufValue::U32(4)},
                                     {"gemma3.attention.sliding_window_pattern", GgufValue::U32(2)},
                                     {"gemma3.attention.key_length", GgufValue::U32(16)}},
                                    {"blk.0.attn_q_norm.weight"});
  Expected<ModelConfig> config = ModelConfigFromGguf(gguf);
  ASSERT_TRUE(config.has_value()) << config.status().message();
  EXPECT_EQ(config->architecture, "gemma3_text");
  EXPECT_EQ(config->activation, GluActivation::kGeluTanh);
  EXPECT_TRUE(config->sandwich_norms);
  EXPECT_TRUE(config->qk_norm);
  EXPECT_FLOAT_EQ(config->embedding_scale, std::sqrt(8.0f));
  EXPECT_FLOAT_EQ(config->attention_scale.value_or(0.0f), 0.25f);
  EXPECT_FLOAT_EQ(config->rope_local_theta.value_or(0.0f), 10000.0f);
  EXPECT_EQ(config->sliding_layers, (std::vector<bool>{true, false}));

  const io::GgufReader flags = Write("gemma3",
                                     {{"gemma3.attention.sliding_window", GgufValue::U32(4)},
                                      {"gemma3.attention.sliding_window_pattern",
                                       GgufValue::IntArray(io::GgufType::kBool, {0, 1})},
                                      {"gemma3.attention.scale", GgufValue::F32(0.125f)},
                                      {"gemma3.rope.freq_base_swa", GgufValue::F32(5000.0f)}},
                                     {});
  Expected<ModelConfig> flagged = ModelConfigFromGguf(flags);
  ASSERT_TRUE(flagged.has_value()) << flagged.status().message();
  EXPECT_EQ(flagged->sliding_layers, (std::vector<bool>{false, true}));
  EXPECT_FLOAT_EQ(flagged->attention_scale.value_or(0.0f), 0.125f);
  EXPECT_FLOAT_EQ(flagged->rope_local_theta.value_or(0.0f), 5000.0f);

  EXPECT_EQ(ModelConfigFromGguf(Write("gemma3",
                                      {{"gemma3.attention.sliding_window_pattern",
                                        GgufValue::IntArray(io::GgufType::kBool, {1})}},
                                      {}))
                .status()
                .code(),
            StatusCode::kInvalidArgument);
}

TEST_F(GgufConfigTest, RejectsUnsupported) {
  EXPECT_EQ(ModelConfigFromGguf(Write("gemma2", {}, {})).status().code(), StatusCode::kUnsupported);
  EXPECT_EQ(
      ModelConfigFromGguf(Write("llama", {{"llama.rope.dimension_count", GgufValue::U32(2)}}, {}))
          .status()
          .code(),
      StatusCode::kUnsupported);
  EXPECT_EQ(ModelConfigFromGguf(
                Write("llama", {{"llama.attention.head_count_kv", GgufValue::U32(0)}}, {}))
                .status()
                .code(),
            StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::llm

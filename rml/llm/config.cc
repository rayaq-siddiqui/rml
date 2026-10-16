#include "rml/llm/config.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "nlohmann/json.hpp"
#include "rml/core/status.h"
#include "rml/io/gguf.h"
#include "rml/io/mapped_file.h"

namespace rml::llm {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kSupported[] = {"llama", "mistral", "mixtral",
                                           "qwen2", "qwen3",   "qwen3_moe"};

bool IsSupported(std::string_view architecture) {
  for (std::string_view name : kSupported) {
    if (name == architecture) {
      return true;
    }
  }
  return false;
}

Status Malformed(std::string_view what) {
  return InvalidArgumentError("config.json: " + std::string(what));
}

bool Has(const Json& object, const char* key) {
  const auto it = object.find(key);
  return it != object.end() && !it->is_null();
}

Expected<std::int64_t> RequiredInt(const Json& object, const char* key) {
  const auto it = object.find(key);
  if (it == object.end() || !it->is_number_integer()) {
    return Malformed(std::string("missing integer ") + key);
  }
  return it->get<std::int64_t>();
}

Expected<std::int64_t> IntOr(const Json& object, const char* key, std::int64_t fallback) {
  if (!Has(object, key)) {
    return fallback;
  }
  return RequiredInt(object, key);
}

Expected<float> FloatOr(const Json& object, const char* key, float fallback) {
  if (!Has(object, key)) {
    return fallback;
  }
  const Json& value = object[key];
  if (!value.is_number()) {
    return Malformed(std::string(key) + " is not a number");
  }
  return value.get<float>();
}

bool BoolOr(const Json& object, const char* key, bool fallback) {
  const auto it = object.find(key);
  return it != object.end() && it->is_boolean() ? it->get<bool>() : fallback;
}

std::string StringOr(const Json& object, const char* key, std::string fallback) {
  const auto it = object.find(key);
  return it != object.end() && it->is_string() ? it->get<std::string>() : fallback;
}

// Llama-style "rope_scaling", or the "rope_parameters" newer configs hold
// rope_theta in as well.
Status ParseRope(const Json& rope, ModelConfig& config) {
  if (!rope.is_object()) {
    return Malformed("rope_scaling is not an object");
  }
  RML_ASSIGN_OR_RETURN(config.rope_theta, FloatOr(rope, "rope_theta", config.rope_theta));
  const std::string type = StringOr(rope, "rope_type", StringOr(rope, "type", "default"));
  RopeScaling& scaling = config.rope_scaling;
  if (type == "default") {
    scaling.type = RopeScalingType::kNone;
    return OkStatus();
  }
  if (type == "linear") {
    scaling.type = RopeScalingType::kLinear;
  } else if (type == "llama3") {
    scaling.type = RopeScalingType::kLlama3;
    RML_ASSIGN_OR_RETURN(scaling.low_freq_factor, FloatOr(rope, "low_freq_factor", 1.0f));
    RML_ASSIGN_OR_RETURN(scaling.high_freq_factor, FloatOr(rope, "high_freq_factor", 4.0f));
  } else if (type == "yarn") {
    scaling.type = RopeScalingType::kYarn;
    RML_ASSIGN_OR_RETURN(scaling.beta_fast, FloatOr(rope, "beta_fast", 32.0f));
    RML_ASSIGN_OR_RETURN(scaling.beta_slow, FloatOr(rope, "beta_slow", 1.0f));
  } else {
    return UnsupportedError("config.json: unsupported rope scaling " + type);
  }
  RML_ASSIGN_OR_RETURN(scaling.factor, FloatOr(rope, "factor", 1.0f));
  RML_ASSIGN_OR_RETURN(scaling.original_max_position,
                       IntOr(rope, "original_max_position_embeddings", config.max_position));
  return OkStatus();
}

Status ParseEos(const Json& root, ModelConfig& config) {
  if (!Has(root, "eos_token_id")) {
    return OkStatus();
  }
  const Json& eos = root["eos_token_id"];
  if (eos.is_number_integer()) {
    config.eos_token_ids = {eos.get<std::int64_t>()};
    return OkStatus();
  }
  if (!eos.is_array()) {
    return Malformed("eos_token_id is not an id or a list of ids");
  }
  for (const Json& id : eos) {
    if (!id.is_number_integer()) {
      return Malformed("eos_token_id is not an id or a list of ids");
    }
    config.eos_token_ids.push_back(id.get<std::int64_t>());
  }
  return OkStatus();
}

Status ParseMoe(const Json& root, ModelConfig& config) {
  if (config.architecture == "mixtral") {
    RML_ASSIGN_OR_RETURN(config.num_experts, RequiredInt(root, "num_local_experts"));
    RML_ASSIGN_OR_RETURN(config.num_experts_per_token, RequiredInt(root, "num_experts_per_tok"));
    config.normalize_expert_weights = true;
  } else if (config.architecture == "qwen3_moe") {
    RML_ASSIGN_OR_RETURN(config.num_experts, RequiredInt(root, "num_experts"));
    RML_ASSIGN_OR_RETURN(config.num_experts_per_token, RequiredInt(root, "num_experts_per_tok"));
    RML_ASSIGN_OR_RETURN(config.intermediate_size, RequiredInt(root, "moe_intermediate_size"));
    config.normalize_expert_weights = BoolOr(root, "norm_topk_prob", false);
    RML_ASSIGN_OR_RETURN(const std::int64_t step, IntOr(root, "decoder_sparse_step", 1));
    const bool dense_layers = Has(root, "mlp_only_layers") && !root["mlp_only_layers"].empty();
    if (step != 1 || dense_layers) {
      return UnsupportedError("config.json: unsupported mix of dense and MoE layers");
    }
  }
  return OkStatus();
}

}  // namespace

Status ValidateConfig(const ModelConfig& c) {
  if (c.vocab_size <= 0 || c.hidden_size <= 0 || c.intermediate_size <= 0 || c.num_layers <= 0 ||
      c.num_heads <= 0 || c.num_kv_heads <= 0 || c.head_dim <= 0 || c.max_position <= 0) {
    return InvalidArgumentError("model config: sizes must be positive");
  }
  if (c.num_heads % c.num_kv_heads != 0) {
    return InvalidArgumentError("model config: " + std::to_string(c.num_heads) +
                                " heads do not split into " + std::to_string(c.num_kv_heads) +
                                " kv groups");
  }
  if (c.head_dim % 2 != 0) {
    return InvalidArgumentError("model config: rotary head_dim must be even");
  }
  if (!(c.rms_norm_eps > 0.0f) || !(c.rope_theta > 0.0f) || !(c.rope_scaling.factor > 0.0f)) {
    return InvalidArgumentError("model config: rms_norm_eps, rope_theta and factor must be > 0");
  }
  if (c.sliding_window && *c.sliding_window <= 0) {
    return InvalidArgumentError("model config: sliding_window must be positive");
  }
  if (c.num_experts < 0 || (c.num_experts > 0 && (c.num_experts_per_token <= 0 ||
                                                  c.num_experts_per_token > c.num_experts))) {
    return InvalidArgumentError("model config: experts per token must be in [1, num_experts]");
  }
  return OkStatus();
}

Expected<ModelConfig> ParseHfConfig(std::string_view json) {
  const Json root = Json::parse(json, nullptr, /*allow_exceptions=*/false);
  if (root.is_discarded() || !root.is_object()) {
    return Malformed("not a JSON object");
  }
  ModelConfig config;
  config.architecture = StringOr(root, "model_type", "");
  if (!IsSupported(config.architecture)) {
    return UnsupportedError("config.json: unsupported model_type \"" + config.architecture + "\"");
  }
  const std::string activation = StringOr(root, "hidden_act", "silu");
  if (activation != "silu") {
    return UnsupportedError("config.json: unsupported hidden_act " + activation);
  }
  if (BoolOr(root, "mlp_bias", false)) {
    return UnsupportedError("config.json: unsupported mlp_bias");
  }
  RML_ASSIGN_OR_RETURN(config.vocab_size, RequiredInt(root, "vocab_size"));
  RML_ASSIGN_OR_RETURN(config.hidden_size, RequiredInt(root, "hidden_size"));
  RML_ASSIGN_OR_RETURN(config.intermediate_size, RequiredInt(root, "intermediate_size"));
  RML_ASSIGN_OR_RETURN(config.num_layers, RequiredInt(root, "num_hidden_layers"));
  RML_ASSIGN_OR_RETURN(config.num_heads, RequiredInt(root, "num_attention_heads"));
  RML_ASSIGN_OR_RETURN(config.num_kv_heads, IntOr(root, "num_key_value_heads", config.num_heads));
  if (config.num_heads <= 0) {
    return Malformed("num_attention_heads must be positive");
  }
  RML_ASSIGN_OR_RETURN(config.head_dim,
                       IntOr(root, "head_dim", config.hidden_size / config.num_heads));
  RML_ASSIGN_OR_RETURN(config.max_position, RequiredInt(root, "max_position_embeddings"));
  RML_ASSIGN_OR_RETURN(config.rms_norm_eps, FloatOr(root, "rms_norm_eps", 1e-6f));
  RML_ASSIGN_OR_RETURN(config.rope_theta, FloatOr(root, "rope_theta", 10000.0f));
  if (Has(root, "rope_parameters")) {
    RML_RETURN_IF_ERROR(ParseRope(root["rope_parameters"], config));
  } else if (Has(root, "rope_scaling")) {
    RML_RETURN_IF_ERROR(ParseRope(root["rope_scaling"], config));
  }
  config.tie_word_embeddings = BoolOr(root, "tie_word_embeddings", false);
  config.attention_bias = config.architecture == "qwen2" || BoolOr(root, "attention_bias", false);
  config.qk_norm = config.architecture == "qwen3" || config.architecture == "qwen3_moe";

  const bool qwen = config.architecture.starts_with("qwen");
  if (qwen && BoolOr(root, "use_sliding_window", false)) {
    return UnsupportedError("config.json: unsupported per-layer sliding window");
  }
  if (!qwen && Has(root, "sliding_window")) {
    RML_ASSIGN_OR_RETURN(config.sliding_window, RequiredInt(root, "sliding_window"));
  }
  RML_RETURN_IF_ERROR(ParseMoe(root, config));
  if (Has(root, "bos_token_id")) {
    RML_ASSIGN_OR_RETURN(config.bos_token_id, RequiredInt(root, "bos_token_id"));
  }
  RML_RETURN_IF_ERROR(ParseEos(root, config));
  RML_RETURN_IF_ERROR(ValidateConfig(config));
  return config;
}

Expected<ModelConfig> LoadHfConfig(const std::string& path) {
  RML_ASSIGN_OR_RETURN(std::shared_ptr<const io::MappedFile> file, io::MappedFile::Open(path));
  const std::string_view json(reinterpret_cast<const char*>(file->data()), file->size());
  Expected<ModelConfig> config = ParseHfConfig(json);
  if (!config.has_value()) {
    return Status(config.status().code(), path + ": " + config.status().message());
  }
  return config;
}

Expected<ModelConfig> ModelConfigFromGguf(const io::GgufReader& gguf) {
  RML_ASSIGN_OR_RETURN(const std::string arch, gguf.GetString("general.architecture"));
  const auto key = [&arch](std::string_view name) { return arch + "." + std::string(name); };
  const auto int_or = [&](std::string_view name, std::int64_t fallback) -> Expected<std::int64_t> {
    return gguf.Contains(key(name)) ? gguf.GetInt(key(name)) : fallback;
  };
  const auto float_or = [&](std::string_view name, double fallback) -> Expected<double> {
    return gguf.Contains(key(name)) ? gguf.GetFloat(key(name)) : fallback;
  };
  const auto has_tensor = [&gguf](const std::string& name) { return gguf.Info(name).has_value(); };

  ModelConfig config;
  RML_ASSIGN_OR_RETURN(config.num_experts, int_or("expert_count", 0));
  if (arch == "llama") {
    config.architecture = config.num_experts > 0 ? "mixtral" : "llama";
  } else if (arch == "qwen2" || arch == "qwen3") {
    config.architecture = arch;
  } else if (arch == "qwen3moe") {
    config.architecture = "qwen3_moe";
  } else {
    return UnsupportedError("gguf: unsupported architecture \"" + arch + "\"");
  }

  RML_ASSIGN_OR_RETURN(config.hidden_size, gguf.GetInt(key("embedding_length")));
  RML_ASSIGN_OR_RETURN(config.num_layers, gguf.GetInt(key("block_count")));
  RML_ASSIGN_OR_RETURN(config.max_position, gguf.GetInt(key("context_length")));
  RML_ASSIGN_OR_RETURN(config.num_heads, gguf.GetInt(key("attention.head_count")));
  RML_ASSIGN_OR_RETURN(config.num_kv_heads, int_or("attention.head_count_kv", config.num_heads));
  if (config.num_heads <= 0) {
    return InvalidArgumentError("gguf: attention.head_count must be positive");
  }
  RML_ASSIGN_OR_RETURN(config.head_dim,
                       int_or("attention.key_length", config.hidden_size / config.num_heads));
  RML_ASSIGN_OR_RETURN(const std::int64_t rope_dims,
                       int_or("rope.dimension_count", config.head_dim));
  if (rope_dims != config.head_dim) {
    return UnsupportedError("gguf: unsupported partial rotary embedding");
  }
  if (config.is_moe()) {
    RML_ASSIGN_OR_RETURN(config.num_experts_per_token, gguf.GetInt(key("expert_used_count")));
    RML_ASSIGN_OR_RETURN(config.intermediate_size,
                         gguf.Contains(key("expert_feed_forward_length"))
                             ? gguf.GetInt(key("expert_feed_forward_length"))
                             : gguf.GetInt(key("feed_forward_length")));
  } else {
    RML_ASSIGN_OR_RETURN(config.intermediate_size, gguf.GetInt(key("feed_forward_length")));
  }
  RML_ASSIGN_OR_RETURN(const double eps, float_or("attention.layer_norm_rms_epsilon", 1e-6));
  RML_ASSIGN_OR_RETURN(const double theta, float_or("rope.freq_base", 10000.0));
  config.rms_norm_eps = static_cast<float>(eps);
  config.rope_theta = static_cast<float>(theta);

  RopeScaling& scaling = config.rope_scaling;
  const std::string scaling_type = gguf.Contains(key("rope.scaling.type"))
                                       ? gguf.GetString(key("rope.scaling.type")).value_or("")
                                       : "none";
  if (scaling_type == "linear") {
    scaling.type = RopeScalingType::kLinear;
  } else if (scaling_type == "yarn") {
    scaling.type = RopeScalingType::kYarn;
  } else if (scaling_type != "none") {
    return UnsupportedError("gguf: unsupported rope scaling \"" + scaling_type + "\"");
  }
  if (has_tensor("rope_freqs.weight")) {
    scaling.type = RopeScalingType::kFrequencyFactors;
  }
  RML_ASSIGN_OR_RETURN(const double factor, float_or("rope.scaling.factor", 1.0));
  scaling.factor = static_cast<float>(factor);
  RML_ASSIGN_OR_RETURN(scaling.original_max_position,
                       int_or("rope.scaling.original_context_length", config.max_position));

  if (gguf.Contains(key("attention.sliding_window"))) {
    RML_ASSIGN_OR_RETURN(config.sliding_window, gguf.GetInt(key("attention.sliding_window")));
  }
  config.tie_word_embeddings = !has_tensor("output.weight");
  config.attention_bias = has_tensor("blk.0.attn_q.bias");
  config.qk_norm = has_tensor("blk.0.attn_q_norm.weight");

  if (gguf.Contains(key("vocab_size"))) {
    RML_ASSIGN_OR_RETURN(config.vocab_size, gguf.GetInt(key("vocab_size")));
  } else {
    RML_ASSIGN_OR_RETURN(const io::GgufTensorInfo embedding, gguf.Info("token_embd.weight"));
    if (embedding.shape.rank() != 2) {
      return InvalidArgumentError("gguf: token_embd.weight is not a matrix");
    }
    config.vocab_size = embedding.shape[0];
  }
  if (gguf.Contains("tokenizer.ggml.bos_token_id")) {
    RML_ASSIGN_OR_RETURN(config.bos_token_id, gguf.GetInt("tokenizer.ggml.bos_token_id"));
  }
  if (gguf.Contains("tokenizer.ggml.eos_token_id")) {
    RML_ASSIGN_OR_RETURN(const std::int64_t eos, gguf.GetInt("tokenizer.ggml.eos_token_id"));
    config.eos_token_ids = {eos};
  }
  RML_RETURN_IF_ERROR(ValidateConfig(config));
  return config;
}

std::int64_t ParameterCount(const ModelConfig& c) {
  const std::int64_t attention =
      c.hidden_size * (c.q_size() + 2 * c.kv_size()) + c.q_size() * c.hidden_size +
      (c.attention_bias ? c.q_size() + 2 * c.kv_size() : 0) + (c.qk_norm ? 2 * c.head_dim : 0);
  const std::int64_t expert = 3 * c.hidden_size * c.intermediate_size;
  const std::int64_t ffn =
      c.is_moe() ? c.num_experts * expert + c.hidden_size * c.num_experts : expert;
  const std::int64_t layer = attention + ffn + 2 * c.hidden_size;
  const std::int64_t embedding = c.vocab_size * c.hidden_size;
  return c.num_layers * layer + c.hidden_size + embedding * (c.tie_word_embeddings ? 1 : 2);
}

}  // namespace rml::llm

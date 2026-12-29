#include "rml/llm/config.h"

#include <cmath>
#include <cstddef>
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
#include "rml/llm/kernels.h"

namespace rml::llm {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kSupported[] = {"llama", "mistral",   "mixtral",     "qwen2",
                                           "qwen3", "qwen3_moe", "gemma3_text", "olmoe"};

constexpr std::int64_t kGemmaSlidingPattern = 6;
constexpr float kGemmaLocalRopeTheta = 10000.0f;

// Far above any real model, and low enough that a hostile file can neither
// overflow a product of sizes nor have a table per layer exhaust memory.
constexpr std::int64_t kMaxLayers = 1 << 14;
constexpr std::int64_t kMaxHeads = 1 << 14;
constexpr std::int64_t kMaxWidth = 1 << 24;
constexpr std::int64_t kMaxVocab = std::int64_t{1} << 31;
constexpr std::int64_t kMaxPositions = std::int64_t{1} << 40;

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

// Gemma 3: sandwich norms, scaled embeddings and an attention scale of its
// own, with every `sliding_window_pattern`-th layer global and the rest
// sliding with a separate RoPE base.
Status ParseGemma(const Json& root, ModelConfig& config) {
  if (Has(root, "final_logit_softcapping") || Has(root, "attn_logit_softcapping")) {
    return UnsupportedError("config.json: unsupported logit soft-capping");
  }
  config.sandwich_norms = true;
  config.embedding_scale = std::sqrt(static_cast<float>(config.hidden_size));
  RML_ASSIGN_OR_RETURN(const float query_scalar,
                       FloatOr(root, "query_pre_attn_scalar", static_cast<float>(config.head_dim)));
  if (!(query_scalar > 0.0f)) {
    return Malformed("query_pre_attn_scalar must be positive");
  }
  config.attention_scale = 1.0f / std::sqrt(query_scalar);
  RML_ASSIGN_OR_RETURN(config.rope_local_theta,
                       FloatOr(root, "rope_local_base_freq", kGemmaLocalRopeTheta));
  if (Has(root, "rope_parameters") && Has(root["rope_parameters"], "sliding_attention")) {
    RML_ASSIGN_OR_RETURN(config.rope_local_theta,
                         FloatOr(root["rope_parameters"]["sliding_attention"], "rope_theta",
                                 *config.rope_local_theta));
  }

  config.sliding_layers.resize(static_cast<std::size_t>(config.num_layers));
  if (Has(root, "layer_types")) {
    const Json& types = root["layer_types"];
    if (!types.is_array() || static_cast<std::int64_t>(types.size()) != config.num_layers) {
      return Malformed("layer_types needs one entry per layer");
    }
    for (std::size_t l = 0; l < types.size(); ++l) {
      const std::string type = types[l].is_string() ? types[l].get<std::string>() : "";
      if (type != "sliding_attention" && type != "full_attention") {
        return Malformed("unknown layer type \"" + type + "\"");
      }
      config.sliding_layers[l] = type == "sliding_attention";
    }
  } else {
    RML_ASSIGN_OR_RETURN(const std::int64_t pattern,
                         IntOr(root, "sliding_window_pattern", kGemmaSlidingPattern));
    if (pattern <= 0) {
      return Malformed("sliding_window_pattern must be positive");
    }
    for (std::int64_t l = 0; l < config.num_layers; ++l) {
      config.sliding_layers[static_cast<std::size_t>(l)] = (l + 1) % pattern != 0;
    }
  }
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
  } else if (config.architecture == "olmoe") {
    RML_ASSIGN_OR_RETURN(config.num_experts, RequiredInt(root, "num_experts"));
    RML_ASSIGN_OR_RETURN(config.num_experts_per_token, RequiredInt(root, "num_experts_per_tok"));
    config.normalize_expert_weights = BoolOr(root, "norm_topk_prob", false);
  }
  return OkStatus();
}

// llama.cpp's Gemma 3 keys. Older files carry neither an attention scale
// nor a sliding pattern, so the defaults follow llama.cpp: the 27B model
// (62 blocks) scales by its hidden width per head, the rest by head_dim.
Status ReadGgufGemma(const io::GgufReader& gguf, ModelConfig& config) {
  config.activation = GluActivation::kGeluTanh;
  config.sandwich_norms = true;
  config.embedding_scale = std::sqrt(static_cast<float>(config.hidden_size));
  if (gguf.Contains("gemma3.attention.scale")) {
    RML_ASSIGN_OR_RETURN(const double scale, gguf.GetFloat("gemma3.attention.scale"));
    config.attention_scale = static_cast<float>(scale);
  } else {
    const std::int64_t width =
        config.num_layers == 62 ? config.hidden_size / config.num_heads : config.head_dim;
    config.attention_scale = 1.0f / std::sqrt(static_cast<float>(width));
  }
  config.rope_local_theta = kGemmaLocalRopeTheta;
  if (gguf.Contains("gemma3.rope.freq_base_swa")) {
    RML_ASSIGN_OR_RETURN(const double theta, gguf.GetFloat("gemma3.rope.freq_base_swa"));
    config.rope_local_theta = static_cast<float>(theta);
  }

  const auto layers = static_cast<std::size_t>(config.num_layers);
  config.sliding_layers.assign(layers, false);
  const std::string pattern_key = "gemma3.attention.sliding_window_pattern";
  std::int64_t pattern = kGemmaSlidingPattern;
  if (gguf.Contains(pattern_key)) {
    // Either a period or, in newer files, one flag per layer.
    if (Expected<std::vector<std::int64_t>> flags = gguf.GetInts(pattern_key); flags.has_value()) {
      if (flags->size() != layers) {
        return InvalidArgumentError("gguf: " + pattern_key + " needs one flag per layer");
      }
      for (std::size_t l = 0; l < layers; ++l) {
        config.sliding_layers[l] = (*flags)[l] != 0;
      }
      return OkStatus();
    }
    RML_ASSIGN_OR_RETURN(pattern, gguf.GetInt(pattern_key));
    if (pattern <= 0) {
      return InvalidArgumentError("gguf: " + pattern_key + " must be positive");
    }
  }
  for (std::size_t l = 0; l < layers; ++l) {
    config.sliding_layers[l] = (static_cast<std::int64_t>(l) + 1) % pattern != 0;
  }
  return OkStatus();
}

Status ValidateLayerCount(std::int64_t num_layers) {
  if (num_layers <= 0 || num_layers > kMaxLayers) {
    return InvalidArgumentError("model config: the number of layers must be in [1, " +
                                std::to_string(kMaxLayers) + "]");
  }
  return OkStatus();
}

}  // namespace

Status ValidateConfig(const ModelConfig& c) {
  RML_RETURN_IF_ERROR(ValidateLayerCount(c.num_layers));
  if (c.vocab_size <= 0 || c.hidden_size <= 0 || c.intermediate_size <= 0 || c.num_layers <= 0 ||
      c.num_heads <= 0 || c.num_kv_heads <= 0 || c.head_dim <= 0 || c.max_position <= 0) {
    return InvalidArgumentError("model config: sizes must be positive");
  }
  if (c.vocab_size > kMaxVocab || c.hidden_size > kMaxWidth || c.intermediate_size > kMaxWidth ||
      c.num_heads > kMaxHeads || c.head_dim > kMaxWidth || c.max_position > kMaxPositions ||
      c.sliding_window.value_or(1) > kMaxPositions || c.num_experts > kMaxExperts) {
    return InvalidArgumentError("model config: a size is implausibly large");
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
  if (!c.sliding_layers.empty() &&
      static_cast<std::int64_t>(c.sliding_layers.size()) != c.num_layers) {
    return InvalidArgumentError("model config: sliding_layers needs one flag per layer");
  }
  if (!(c.embedding_scale > 0.0f) || (c.attention_scale && !(*c.attention_scale > 0.0f)) ||
      (c.rope_local_theta && !(*c.rope_local_theta > 0.0f))) {
    return InvalidArgumentError(
        "model config: embedding_scale, attention_scale and rope_local_theta must be > 0");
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
  const std::string activation =
      StringOr(root, "hidden_activation", StringOr(root, "hidden_act", "silu"));
  if (activation == "silu") {
    config.activation = GluActivation::kSilu;
  } else if (activation == "gelu_pytorch_tanh") {
    config.activation = GluActivation::kGeluTanh;
  } else {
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
  // The defaults of transformers' config classes, which some checkpoints rely on.
  const bool wide_eps = config.architecture == "mixtral" || config.architecture == "olmoe";
  RML_ASSIGN_OR_RETURN(config.rms_norm_eps,
                       FloatOr(root, "rms_norm_eps", wide_eps ? 1e-5f : 1e-6f));
  RML_ASSIGN_OR_RETURN(config.rope_theta, FloatOr(root, "rope_theta", 10000.0f));
  if (Has(root, "rope_parameters")) {
    const Json& rope = root["rope_parameters"];
    // Per-layer-type parameters: the global layers' set is the main one.
    RML_RETURN_IF_ERROR(
        ParseRope(Has(rope, "full_attention") ? rope["full_attention"] : rope, config));
  } else if (Has(root, "rope_scaling")) {
    RML_RETURN_IF_ERROR(ParseRope(root["rope_scaling"], config));
  }
  const bool gemma = config.architecture == "gemma3_text";
  config.tie_word_embeddings = BoolOr(root, "tie_word_embeddings", gemma);
  config.attention_bias = config.architecture == "qwen2" || BoolOr(root, "attention_bias", false);
  const bool olmoe = config.architecture == "olmoe";
  config.qk_norm =
      config.architecture == "qwen3" || config.architecture == "qwen3_moe" || gemma || olmoe;
  config.qk_norm_whole = olmoe;
  if (Has(root, "clip_qkv")) {
    return UnsupportedError("config.json: unsupported clip_qkv");
  }

  const bool qwen = config.architecture.starts_with("qwen");
  if (qwen && BoolOr(root, "use_sliding_window", false)) {
    return UnsupportedError("config.json: unsupported per-layer sliding window");
  }
  if (!qwen && Has(root, "sliding_window")) {
    RML_ASSIGN_OR_RETURN(config.sliding_window, RequiredInt(root, "sliding_window"));
  }
  RML_RETURN_IF_ERROR(ParseMoe(root, config));
  if (gemma) {
    RML_RETURN_IF_ERROR(ValidateLayerCount(config.num_layers));
    RML_RETURN_IF_ERROR(ParseGemma(root, config));
  }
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
  } else if (arch == "gemma3") {
    config.architecture = "gemma3_text";
  } else if (arch == "olmoe") {
    config.architecture = arch;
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
    // llama.cpp renormalizes the chosen experts' weights for every MoE
    // architecture but OLMoE unless the file says otherwise.
    config.normalize_expert_weights = arch != "olmoe";
    if (gguf.Contains(key("expert_weights_norm"))) {
      RML_ASSIGN_OR_RETURN(const std::int64_t norm, gguf.GetInt(key("expert_weights_norm")));
      config.normalize_expert_weights = norm != 0;
    }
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
  if (arch == "gemma3") {
    RML_RETURN_IF_ERROR(ValidateLayerCount(config.num_layers));
    RML_RETURN_IF_ERROR(ReadGgufGemma(gguf, config));
  }
  config.tie_word_embeddings = !has_tensor("output.weight");
  config.attention_bias = has_tensor("blk.0.attn_q.bias");
  config.qk_norm = has_tensor("blk.0.attn_q_norm.weight");
  if (config.qk_norm) {
    RML_ASSIGN_OR_RETURN(const io::GgufTensorInfo q_norm, gguf.Info("blk.0.attn_q_norm.weight"));
    config.qk_norm_whole = q_norm.shape.rank() == 1 && q_norm.shape[0] != config.head_dim;
  }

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
      (c.attention_bias ? c.q_size() + 2 * c.kv_size() : 0) +
      (c.qk_norm ? (c.qk_norm_whole ? c.q_size() + c.kv_size() : 2 * c.head_dim) : 0);
  const std::int64_t expert = 3 * c.hidden_size * c.intermediate_size;
  const std::int64_t ffn =
      c.is_moe() ? c.num_experts * expert + c.hidden_size * c.num_experts : expert;
  const std::int64_t layer = attention + ffn + (c.sandwich_norms ? 4 : 2) * c.hidden_size;
  const std::int64_t embedding = c.vocab_size * c.hidden_size;
  return c.num_layers * layer + c.hidden_size + embedding * (c.tie_word_embeddings ? 1 : 2);
}

}  // namespace rml::llm

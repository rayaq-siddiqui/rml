#ifndef RML_LLM_CONFIG_H_
#define RML_LLM_CONFIG_H_

// The shape of a decoder-only transformer, read from a Hugging Face
// config.json or from GGUF metadata.
// https://rayaq.ca/ml-models/decoder-only-llm
//
// Every supported model is one recipe with switches: pre-norm RMSNorm blocks,
// rotary positions, grouped-query attention and a SwiGLU feed-forward network
// (dense, or a routed mixture of experts). The architectures differ only in
// which switches they flip:
//
//   llama, mistral   the base recipe; Mistral adds a sliding window
//   mixtral          eight experts, two per token
//   qwen2            biases on the q/k/v projections
//   qwen3            RMSNorm on each head's queries and keys
//   qwen3_moe        qwen3 with routed experts
//   gemma3_text      a GELU-tanh gated FFN, (1 + w) RMSNorm with a second
//                    norm after attention and the FFN, scaled embeddings,
//                    and sliding-window layers with their own RoPE base

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "rml/core/status.h"
#include "rml/io/gguf.h"
#include "rml/llm/kernels.h"

namespace rml::llm {

enum class RopeScalingType {
  kNone,
  // Positions divided by `factor` (position interpolation).
  kLinear,
  // Llama 3.1: low frequencies divided by `factor`, high ones kept, a smooth
  // ramp between.
  kLlama3,
  // GGUF Llama 3.1: the same ramp, precomputed per dimension in the
  // "rope_freqs.weight" tensor.
  kFrequencyFactors,
  // YaRN: per-dimension interpolation plus an attention temperature.
  kYarn,
};

struct RopeScaling {
  RopeScalingType type = RopeScalingType::kNone;
  float factor = 1.0f;
  std::int64_t original_max_position = 0;
  float low_freq_factor = 1.0f;   // kLlama3
  float high_freq_factor = 4.0f;  // kLlama3
  float beta_fast = 32.0f;        // kYarn
  float beta_slow = 1.0f;         // kYarn
};

struct ModelConfig {
  // The Hugging Face model_type ("llama", "qwen3_moe"); names the tensors.
  std::string architecture;
  std::int64_t vocab_size = 0;
  std::int64_t hidden_size = 0;
  // The dense FFN width; for a mixture of experts, each expert's width.
  std::int64_t intermediate_size = 0;
  std::int64_t num_layers = 0;
  std::int64_t num_heads = 0;
  std::int64_t num_kv_heads = 0;
  std::int64_t head_dim = 0;
  std::int64_t max_position = 0;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 10000.0f;
  RopeScaling rope_scaling;
  // The output head reuses the token embedding matrix.
  bool tie_word_embeddings = false;
  bool attention_bias = false;  // Biases on q, k and v.
  bool qk_norm = false;
  // The q and k norms span every head at once (OLMoE) instead of one head.
  bool qk_norm_whole = false;
  GluActivation activation = GluActivation::kSilu;
  // Token embeddings are multiplied by this before the first layer.
  float embedding_scale = 1.0f;
  // A second RMSNorm on the attention and FFN outputs, before each residual
  // add.
  bool sandwich_norms = false;
  // Query-key logits are multiplied by this; 1/sqrt(head_dim) when unset.
  std::optional<float> attention_scale;
  // Each token attends to at most this many previous positions, itself
  // included.
  std::optional<std::int64_t> sliding_window;
  // Which layers use sliding_window, one flag per layer; empty means all.
  std::vector<bool> sliding_layers;
  // The RoPE base of sliding layers, which then use no scaling; unset means
  // every layer shares rope_theta and rope_scaling.
  std::optional<float> rope_local_theta;
  // Mixture of experts: zero experts means a dense FFN.
  std::int64_t num_experts = 0;
  std::int64_t num_experts_per_token = 0;
  // Renormalize the chosen experts' router weights to sum to one.
  bool normalize_expert_weights = true;
  std::optional<std::int64_t> bos_token_id;
  std::vector<std::int64_t> eos_token_ids;

  bool is_moe() const { return num_experts > 0; }
  bool IsSlidingLayer(std::int64_t layer) const {
    return sliding_window.has_value() &&
           (sliding_layers.empty() || sliding_layers[static_cast<std::size_t>(layer)]);
  }
  std::int64_t q_size() const { return num_heads * head_dim; }
  std::int64_t kv_size() const { return num_kv_heads * head_dim; }
};

inline constexpr std::int64_t kMaxExperts = 256;

// Checks sizes are positive, small enough that products of them cannot
// overflow, and consistent (heads divide into kv groups, head_dim is even,
// experts per token within the expert count).
Status ValidateConfig(const ModelConfig& config);

// Parses a Hugging Face config.json. Architectures outside the list above,
// activations other than SiLU and GELU-tanh, logit soft-capping and per-layer
// variations other than Gemma's sliding layers (Qwen's use_sliding_window,
// sparse MoE steps) return kUnsupported.
Expected<ModelConfig> ParseHfConfig(std::string_view json);
Expected<ModelConfig> LoadHfConfig(const std::string& path);

// Reads `general.architecture` and the `<arch>.*` keys. Switches GGUF has no
// key for (tied head, q/k/v bias, QK-norm, Llama 3 frequency factors) are
// read off the tensor table.
Expected<ModelConfig> ModelConfigFromGguf(const io::GgufReader& gguf);

// Weights in the model, counting a tied head once.
std::int64_t ParameterCount(const ModelConfig& config);

}  // namespace rml::llm

#endif  // RML_LLM_CONFIG_H_

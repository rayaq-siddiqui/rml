#include "rml/llm/decoder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/io/gguf.h"
#include "rml/io/safetensors_model.h"
#include "rml/llm/config.h"
#include "rml/llm/kernels.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/rope.h"
#include "rml/llm/tokenizer.h"
#include "rml/llm/weight_source.h"

namespace rml::llm {
namespace {

std::size_t Size(std::int64_t n) { return static_cast<std::size_t>(n); }

void Grow(std::vector<float>& buffer, std::int64_t size) {
  if (buffer.size() < Size(size)) buffer.resize(Size(size));
}

void AddBias(float* rows, std::int64_t n, const std::vector<float>& bias) {
  if (bias.empty()) return;
  const std::int64_t size = static_cast<std::int64_t>(bias.size());
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = 0; j < size; ++j) rows[i * size + j] += bias[Size(j)];
  }
}

// RMSNorm over each of `count` consecutive vectors of weight.size(), in place.
void NormEach(float* x, std::int64_t count, const std::vector<float>& weight, float eps) {
  const std::int64_t size = static_cast<std::int64_t>(weight.size());
  for (std::int64_t i = 0; i < count; ++i)
    RmsNorm(x + i * size, weight.data(), size, eps, x + i * size);
}

// GGUF's Llama converter permutes q and k rows into interleaved pairs.
RopeStyle GgufRopeStyle(const ModelConfig& config) {
  const std::string& arch = config.architecture;
  return arch == "llama" || arch == "mistral" || arch == "mixtral" ? RopeStyle::kInterleaved
                                                                   : RopeStyle::kHalf;
}

}  // namespace

Expected<DecoderLM> DecoderLM::Load(const std::string& path) {
  if (std::filesystem::is_directory(path)) return FromHf(path);
  RML_ASSIGN_OR_RETURN(io::GgufReader gguf, io::GgufReader::Open(path));
  return FromGguf(std::move(gguf));
}

Expected<DecoderLM> DecoderLM::FromGguf(io::GgufReader gguf) {
  RML_ASSIGN_OR_RETURN(ModelConfig config, ModelConfigFromGguf(gguf));
  const RopeStyle style = GgufRopeStyle(config);
  return Create(std::move(config), WeightSource::FromGguf(std::move(gguf)), style);
}

Expected<DecoderLM> DecoderLM::FromHf(const std::string& directory) {
  RML_ASSIGN_OR_RETURN(ModelConfig config, LoadHfConfig(directory + "/config.json"));
  RML_ASSIGN_OR_RETURN(io::SafetensorsModel model, io::SafetensorsModel::Open(directory));
  std::string architecture = config.architecture;
  return Create(std::move(config),
                WeightSource::FromSafetensors(std::move(model), std::move(architecture)),
                RopeStyle::kHalf);
}

Expected<DecoderLM> DecoderLM::Create(ModelConfig config, WeightSource weights, RopeStyle style) {
  RML_RETURN_IF_ERROR(ValidateConfig(config));
  std::vector<float> freq_factors;
  if (config.rope_scaling.type == RopeScalingType::kFrequencyFactors) {
    RML_ASSIGN_OR_RETURN(freq_factors, weights.Vector("rope_freqs.weight", config.head_dim / 2));
  }
  RML_ASSIGN_OR_RETURN(Rope rope, Rope::Create(config, style, freq_factors));
  DecoderLM model(std::move(config), std::move(weights), std::move(rope));
  RML_RETURN_IF_ERROR(model.LoadLayers());
  return model;
}

Status DecoderLM::LoadLayers() {
  const ModelConfig& c = config_;
  const WeightSource& w = weights_;
  RML_ASSIGN_OR_RETURN(embedding_, w.Matrix("token_embd.weight", c.vocab_size, c.hidden_size));
  if (c.tie_word_embeddings) {
    output_ = embedding_;
  } else {
    RML_ASSIGN_OR_RETURN(output_, w.Matrix("output.weight", c.vocab_size, c.hidden_size));
  }
  RML_ASSIGN_OR_RETURN(output_norm_, w.Vector("output_norm.weight", c.hidden_size));
  layers_.resize(Size(c.num_layers));
  for (std::int64_t l = 0; l < c.num_layers; ++l) {
    Layer& layer = layers_[Size(l)];
    const std::string p = "blk." + std::to_string(l) + ".";
    RML_ASSIGN_OR_RETURN(layer.attn_norm, w.Vector(p + "attn_norm.weight", c.hidden_size));
    RML_ASSIGN_OR_RETURN(layer.ffn_norm, w.Vector(p + "ffn_norm.weight", c.hidden_size));
    RML_ASSIGN_OR_RETURN(layer.q, w.Matrix(p + "attn_q.weight", c.q_size(), c.hidden_size));
    RML_ASSIGN_OR_RETURN(layer.k, w.Matrix(p + "attn_k.weight", c.kv_size(), c.hidden_size));
    RML_ASSIGN_OR_RETURN(layer.v, w.Matrix(p + "attn_v.weight", c.kv_size(), c.hidden_size));
    RML_ASSIGN_OR_RETURN(layer.o, w.Matrix(p + "attn_output.weight", c.hidden_size, c.q_size()));
    if (c.attention_bias) {
      RML_ASSIGN_OR_RETURN(layer.q_bias, w.Vector(p + "attn_q.bias", c.q_size()));
      RML_ASSIGN_OR_RETURN(layer.k_bias, w.Vector(p + "attn_k.bias", c.kv_size()));
      RML_ASSIGN_OR_RETURN(layer.v_bias, w.Vector(p + "attn_v.bias", c.kv_size()));
    }
    if (c.qk_norm) {
      RML_ASSIGN_OR_RETURN(layer.q_norm, w.Vector(p + "attn_q_norm.weight", c.head_dim));
      RML_ASSIGN_OR_RETURN(layer.k_norm, w.Vector(p + "attn_k_norm.weight", c.head_dim));
    }
    const std::int64_t inter = c.intermediate_size;
    if (!c.is_moe()) {
      RML_ASSIGN_OR_RETURN(layer.gate, w.Matrix(p + "ffn_gate.weight", inter, c.hidden_size));
      RML_ASSIGN_OR_RETURN(layer.up, w.Matrix(p + "ffn_up.weight", inter, c.hidden_size));
      RML_ASSIGN_OR_RETURN(layer.down, w.Matrix(p + "ffn_down.weight", c.hidden_size, inter));
      continue;
    }
    RML_ASSIGN_OR_RETURN(layer.router,
                         w.Matrix(p + "ffn_gate_inp.weight", c.num_experts, c.hidden_size));
    for (std::int64_t e = 0; e < c.num_experts; ++e) {
      RML_ASSIGN_OR_RETURN(WeightMatrix gate,
                           w.ExpertMatrix(l, FfnPart::kGate, e, inter, c.hidden_size));
      RML_ASSIGN_OR_RETURN(WeightMatrix up,
                           w.ExpertMatrix(l, FfnPart::kUp, e, inter, c.hidden_size));
      RML_ASSIGN_OR_RETURN(WeightMatrix down,
                           w.ExpertMatrix(l, FfnPart::kDown, e, c.hidden_size, inter));
      layer.expert_gate.push_back(gate);
      layer.expert_up.push_back(up);
      layer.expert_down.push_back(down);
    }
  }
  return OkStatus();
}

Expected<KvCache> DecoderLM::NewCache(std::int64_t max_tokens) const {
  return KvCache::Create(config_, max_tokens);
}

void DecoderLM::Reserve(std::int64_t n, std::int64_t capacity) {
  const ModelConfig& c = config_;
  Grow(ws_.x, n * c.hidden_size);
  Grow(ws_.normed, n * c.hidden_size);
  Grow(ws_.q, n * c.q_size());
  Grow(ws_.k, n * c.kv_size());
  Grow(ws_.v, n * c.kv_size());
  Grow(ws_.attn, n * c.q_size());
  Grow(ws_.proj, n * c.hidden_size);
  // Experts run one token at a time.
  const std::int64_t ffn_rows = c.is_moe() ? 1 : n;
  Grow(ws_.gate, ffn_rows * c.intermediate_size);
  Grow(ws_.up, ffn_rows * c.intermediate_size);
  Grow(ws_.ffn_out, n * c.hidden_size);
  Grow(ws_.router, n * c.num_experts);
  Grow(ws_.cos, n * c.head_dim / 2);
  Grow(ws_.sin, n * c.head_dim / 2);
  Grow(ws_.scores, c.num_heads * capacity);
  std::size_t quantized = QuantizedInputBytes(output_, n);
  const auto need = [&](const WeightMatrix& w) {
    quantized = std::max(quantized, QuantizedInputBytes(w, n));
  };
  for (const Layer& layer : layers_) {
    for (const WeightMatrix* w : {&layer.q, &layer.k, &layer.v, &layer.o, &layer.gate, &layer.up,
                                  &layer.down, &layer.router}) {
      need(*w);
    }
    for (const auto* experts : {&layer.expert_gate, &layer.expert_up, &layer.expert_down}) {
      for (const WeightMatrix& w : *experts) need(w);
    }
  }
  if (ws_.quantized_input.size() < quantized) ws_.quantized_input.resize(quantized);
}

void DecoderLM::Mul(const WeightMatrix& w, const float* x, std::int64_t n, float* y) {
  MatMul(w, x, n, y, pool_, ws_.quantized_input);
}

Status DecoderLM::Forward(std::span<const TokenId> tokens, KvCache& cache, std::span<float> logits,
                          bool all_logits) {
  const ModelConfig& c = config_;
  const std::int64_t n = static_cast<std::int64_t>(tokens.size());
  if (n == 0) return InvalidArgumentError("Forward: no tokens");
  for (TokenId id : tokens) {
    if (id < 0 || id >= c.vocab_size) {
      return InvalidArgumentError("Forward: token id " + std::to_string(id) + " out of range");
    }
  }
  const std::int64_t num_logits = all_logits ? n : 1;
  if (static_cast<std::int64_t>(logits.size()) != num_logits * c.vocab_size) {
    return InvalidArgumentError("Forward: logits must hold " +
                                std::to_string(num_logits * c.vocab_size) + " floats");
  }
  if (cache.num_layers() != c.num_layers || cache.kv_size() != c.kv_size()) {
    return InvalidArgumentError("Forward: cache was made for a different model");
  }
  const std::int64_t start = cache.size();
  RML_RETURN_IF_ERROR(cache.Extend(n));
  Reserve(n, cache.capacity());

  const std::int64_t hidden = c.hidden_size;
  float* x = ws_.x.data();
  for (std::int64_t i = 0; i < n; ++i) {
    DequantizeRow(embedding_, tokens[Size(i)], {x + i * hidden, Size(hidden)});
  }
  const std::int64_t half = c.head_dim / 2;
  for (std::int64_t i = 0; i < n; ++i) {
    rope_.Angles(start + i, {ws_.cos.data() + i * half, Size(half)},
                 {ws_.sin.data() + i * half, Size(half)});
  }

  for (std::int64_t l = 0; l < c.num_layers; ++l) {
    const Layer& layer = layers_[Size(l)];
    for (std::int64_t i = 0; i < n; ++i) {
      RmsNorm(x + i * hidden, layer.attn_norm.data(), hidden, c.rms_norm_eps,
              ws_.normed.data() + i * hidden);
    }
    Attention(layer, l, n, start, cache);
    for (std::int64_t i = 0; i < n * hidden; ++i) x[i] += ws_.proj[Size(i)];

    for (std::int64_t i = 0; i < n; ++i) {
      RmsNorm(x + i * hidden, layer.ffn_norm.data(), hidden, c.rms_norm_eps,
              ws_.normed.data() + i * hidden);
    }
    if (c.is_moe()) {
      MoeFfn(layer, n);
    } else {
      DenseFfn(layer, n);
    }
    for (std::int64_t i = 0; i < n * hidden; ++i) x[i] += ws_.ffn_out[Size(i)];
  }

  const std::int64_t first = n - num_logits;
  for (std::int64_t i = first; i < n; ++i) {
    RmsNorm(x + i * hidden, output_norm_.data(), hidden, c.rms_norm_eps,
            ws_.normed.data() + (i - first) * hidden);
  }
  Mul(output_, ws_.normed.data(), num_logits, logits.data());
  return OkStatus();
}

void DecoderLM::Attention(const Layer& layer, std::int64_t l, std::int64_t n, std::int64_t start,
                          KvCache& cache) {
  const ModelConfig& c = config_;
  const std::int64_t head_dim = c.head_dim;
  const std::int64_t half = head_dim / 2;
  float* q = ws_.q.data();
  float* k = ws_.k.data();
  float* v = ws_.v.data();
  Mul(layer.q, ws_.normed.data(), n, q);
  Mul(layer.k, ws_.normed.data(), n, k);
  Mul(layer.v, ws_.normed.data(), n, v);
  AddBias(q, n, layer.q_bias);
  AddBias(k, n, layer.k_bias);
  AddBias(v, n, layer.v_bias);
  if (c.qk_norm) {
    NormEach(q, n * c.num_heads, layer.q_norm, c.rms_norm_eps);
    NormEach(k, n * c.num_kv_heads, layer.k_norm, c.rms_norm_eps);
  }
  for (std::int64_t i = 0; i < n; ++i) {
    const std::span<const float> cos(ws_.cos.data() + i * half, Size(half));
    const std::span<const float> sin(ws_.sin.data() + i * half, Size(half));
    rope_.Apply(q + i * c.q_size(), c.num_heads, cos, sin);
    rope_.Apply(k + i * c.kv_size(), c.num_kv_heads, cos, sin);
    std::copy_n(k + i * c.kv_size(), c.kv_size(), cache.Key(l, start + i));
    std::copy_n(v + i * c.kv_size(), c.kv_size(), cache.Value(l, start + i));
  }

  const std::int64_t group = c.num_heads / c.num_kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const std::int64_t capacity = cache.capacity();
  const KvCache& kv = cache;
  auto heads = [&](std::int64_t h_begin, std::int64_t h_end) {
    for (std::int64_t h = h_begin; h < h_end; ++h) {
      const std::int64_t kv_offset = (h / group) * head_dim;
      float* scores = ws_.scores.data() + h * capacity;
      for (std::int64_t i = 0; i < n; ++i) {
        const std::int64_t pos = start + i;
        const std::int64_t lo =
            c.sliding_window ? std::max<std::int64_t>(0, pos - *c.sliding_window + 1) : 0;
        const float* qh = q + i * c.q_size() + h * head_dim;
        for (std::int64_t j = lo; j <= pos; ++j) {
          const float* kh = kv.Key(l, j) + kv_offset;
          float dot = 0.0f;
          for (std::int64_t d = 0; d < head_dim; ++d) dot += qh[d] * kh[d];
          scores[j - lo] = dot * scale;
        }
        Softmax(scores, pos - lo + 1);
        float* out = ws_.attn.data() + i * c.q_size() + h * head_dim;
        std::fill_n(out, head_dim, 0.0f);
        for (std::int64_t j = lo; j <= pos; ++j) {
          const float* vh = kv.Value(l, j) + kv_offset;
          const float p = scores[j - lo];
          for (std::int64_t d = 0; d < head_dim; ++d) out[d] += p * vh[d];
        }
      }
    }
  };
  if (pool_ != nullptr) {
    pool_->ParallelFor(0, c.num_heads, 1, heads);
  } else {
    heads(0, c.num_heads);
  }
  Mul(layer.o, ws_.attn.data(), n, ws_.proj.data());
}

void DecoderLM::DenseFfn(const Layer& layer, std::int64_t n) {
  const std::int64_t inter = config_.intermediate_size;
  Mul(layer.gate, ws_.normed.data(), n, ws_.gate.data());
  Mul(layer.up, ws_.normed.data(), n, ws_.up.data());
  SwiGlu(ws_.gate.data(), ws_.up.data(), n * inter, ws_.gate.data());
  Mul(layer.down, ws_.gate.data(), n, ws_.ffn_out.data());
}

void DecoderLM::MoeFfn(const Layer& layer, std::int64_t n) {
  const ModelConfig& c = config_;
  const std::int64_t hidden = c.hidden_size;
  const std::int64_t num_experts = c.num_experts;
  const std::int64_t top_k = c.num_experts_per_token;
  Mul(layer.router, ws_.normed.data(), n, ws_.router.data());
  std::fill_n(ws_.ffn_out.data(), n * hidden, 0.0f);
  // Expert ids and weights for one token; the expert count is small.
  constexpr std::int64_t kMaxExperts = 256;
  RML_CHECK(num_experts <= kMaxExperts, "too many experts");
  std::int64_t chosen[kMaxExperts];
  float* down_out = ws_.proj.data();
  for (std::int64_t i = 0; i < n; ++i) {
    float* probs = ws_.router.data() + i * num_experts;
    Softmax(probs, num_experts);
    // Top-k by repeated selection; ties go to the lower expert id.
    float total = 0.0f;
    for (std::int64_t s = 0; s < top_k; ++s) {
      std::int64_t best = -1;
      for (std::int64_t e = 0; e < num_experts; ++e) {
        if (std::find(chosen, chosen + s, e) != chosen + s) continue;
        if (best < 0 || probs[e] > probs[best]) best = e;
      }
      chosen[s] = best;
      total += probs[best];
    }
    const float* xi = ws_.normed.data() + i * hidden;
    float* out = ws_.ffn_out.data() + i * hidden;
    for (std::int64_t s = 0; s < top_k; ++s) {
      const std::size_t e = Size(chosen[s]);
      const float weight = c.normalize_expert_weights ? probs[e] / total : probs[e];
      Mul(layer.expert_gate[e], xi, 1, ws_.gate.data());
      Mul(layer.expert_up[e], xi, 1, ws_.up.data());
      SwiGlu(ws_.gate.data(), ws_.up.data(), c.intermediate_size, ws_.gate.data());
      Mul(layer.expert_down[e], ws_.gate.data(), 1, down_out);
      for (std::int64_t d = 0; d < hidden; ++d) out[d] += weight * down_out[d];
    }
  }
}

}  // namespace rml::llm

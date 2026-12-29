#include "rml/llm/decoder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/io/gguf.h"
#include "rml/io/safetensors_model.h"
#include "rml/llm/attention.h"
#include "rml/llm/config.h"
#include "rml/llm/kernels.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/rope.h"
#include "rml/llm/tokenizer.h"
#include "rml/llm/weight_source.h"
#include "rml/quant/blocks.h"
#include "rml/quant/dequantize.h"
#include "rml/quant/ggml_type.h"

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
  std::optional<Rope> local_rope;
  if (config.rope_local_theta) {
    ModelConfig local = config;
    local.rope_theta = *config.rope_local_theta;
    local.rope_scaling = {};
    RML_ASSIGN_OR_RETURN(local_rope, Rope::Create(local, style, {}));
  }
  DecoderLM model(std::move(config), std::move(weights), std::move(rope), std::move(local_rope));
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
  output_gap_begin_ = output_.rows;
  RML_ASSIGN_OR_RETURN(output_norm_, w.Vector("output_norm.weight", c.hidden_size));
  layers_.resize(Size(c.num_layers));
  for (std::int64_t l = 0; l < c.num_layers; ++l) {
    Layer& layer = layers_[Size(l)];
    const std::string p = "blk." + std::to_string(l) + ".";
    RML_ASSIGN_OR_RETURN(layer.attn_norm, w.Vector(p + "attn_norm.weight", c.hidden_size));
    RML_ASSIGN_OR_RETURN(layer.ffn_norm, w.Vector(p + "ffn_norm.weight", c.hidden_size));
    if (c.sandwich_norms) {
      RML_ASSIGN_OR_RETURN(layer.post_attn_norm,
                           w.Vector(p + "post_attention_norm.weight", c.hidden_size));
      RML_ASSIGN_OR_RETURN(layer.post_ffn_norm,
                           w.Vector(p + "post_ffw_norm.weight", c.hidden_size));
    }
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
      const std::int64_t q_norm_size = c.qk_norm_whole ? c.q_size() : c.head_dim;
      const std::int64_t k_norm_size = c.qk_norm_whole ? c.kv_size() : c.head_dim;
      RML_ASSIGN_OR_RETURN(layer.q_norm, w.Vector(p + "attn_q_norm.weight", q_norm_size));
      RML_ASSIGN_OR_RETURN(layer.k_norm, w.Vector(p + "attn_k_norm.weight", k_norm_size));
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

std::int64_t DecoderLM::WeightBytes() const {
  std::size_t bytes = output_.data.size();
  for (const Layer& layer : layers_) {
    for (const WeightMatrix* w :
         {&layer.q, &layer.k, &layer.v, &layer.o, &layer.gate, &layer.up, &layer.down}) {
      bytes += w->data.size();
    }
    for (const auto* experts : {&layer.expert_gate, &layer.expert_up, &layer.expert_down}) {
      for (const WeightMatrix& w : *experts) bytes += w.data.size();
    }
  }
  return static_cast<std::int64_t>(bytes);
}

std::uint64_t DecoderLM::Fingerprint() const {
  std::uint64_t hash = 0xCBF29CE484222325;  // FNV-1a
  const auto add = [&hash](std::uint64_t v) { hash = (hash ^ v) * 0x100000001B3; };
  const auto add_matrix = [&](const WeightMatrix& w) {
    add(static_cast<std::uint64_t>(w.type));
    add(static_cast<std::uint64_t>(w.rows));
    add(static_cast<std::uint64_t>(w.cols));
    constexpr std::size_t kSample = 64;
    for (const std::size_t at : {std::size_t{0}, w.data.size() / 2}) {
      const auto sample = w.data.subspan(at);
      for (const std::byte b : sample.first(std::min(kSample, sample.size()))) {
        add(static_cast<std::uint64_t>(b));
      }
    }
  };
  add_matrix(embedding_);
  add_matrix(output_);
  for (const Layer& layer : layers_) {
    for (const WeightMatrix* w : {&layer.q, &layer.k, &layer.v, &layer.o, &layer.gate, &layer.up,
                                  &layer.down, &layer.router}) {
      add_matrix(*w);
    }
    for (const auto* experts : {&layer.expert_gate, &layer.expert_up, &layer.expert_down}) {
      for (const WeightMatrix& w : *experts) add_matrix(w);
    }
  }
  return hash;
}

DecoderLM DecoderLM::DraftCopy() const {
  // Byte-pair vocabularies list tokens from the most to the least frequent,
  // with the control tokens at the end.
  constexpr std::int64_t kCommon = 32768;
  constexpr std::int64_t kLast = 512;
  DecoderLM copy = *this;
  copy.ws_ = {};
  auto owned = std::make_shared<std::vector<std::vector<std::byte>>>();
  const auto coarsen = [&](WeightMatrix& w) {
    if (w.type != quant::GgmlType::kQ8_0) return;
    // Q4_K has fewer scales, so its products are faster.
    const bool whole = w.cols % static_cast<std::int64_t>(quant::kSuperBlock) == 0;
    const auto requantize = whole ? &quant::RequantizeQ8_0ToQ4_K : &quant::RequantizeQ8_0ToQ4_0;
    WeightMatrix q{whole ? quant::GgmlType::kQ4_K : quant::GgmlType::kQ4_0, w.rows, w.cols, {}};
    std::vector<std::byte>& data =
        owned->emplace_back(static_cast<std::size_t>(w.rows) * q.row_bytes());
    const auto run = [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t r = lo; r < hi; ++r) {
        requantize(w.Row(r), std::span(data).subspan(static_cast<std::size_t>(r) * q.row_bytes(),
                                                     q.row_bytes()));
      }
    };
    if (pool_ != nullptr) {
      pool_->ParallelFor(0, w.rows, 64, run);
    } else {
      run(0, w.rows);
    }
    q.data = data;
    w = q;
  };
  if (output_.rows > kCommon + kLast) {
    const std::size_t row = output_.row_bytes();
    std::vector<std::byte>& data =
        owned->emplace_back(static_cast<std::size_t>(kCommon + kLast) * row);
    const auto common = output_.data.first(static_cast<std::size_t>(kCommon) * row);
    const auto last = output_.data.last(static_cast<std::size_t>(kLast) * row);
    std::copy(last.begin(), last.end(), std::copy(common.begin(), common.end(), data.begin()));
    copy.output_ = {output_.type, kCommon + kLast, output_.cols, data};
    copy.output_gap_begin_ = kCommon;
  }
  coarsen(copy.output_);
  for (Layer& layer : copy.layers_) {
    for (WeightMatrix* w :
         {&layer.q, &layer.k, &layer.v, &layer.o, &layer.gate, &layer.up, &layer.down}) {
      coarsen(*w);
    }
    for (auto* experts : {&layer.expert_gate, &layer.expert_up, &layer.expert_down}) {
      for (WeightMatrix& w : *experts) coarsen(w);
    }
  }
  copy.owned_ = std::move(owned);
  return copy;
}

Expected<KvCache> DecoderLM::NewCache(std::int64_t max_tokens, DType dtype) const {
  return KvCache::Create(config_, max_tokens, /*page_size=*/16, dtype);
}

void DecoderLM::Reserve(std::int64_t n) {
  const ModelConfig& c = config_;
  Grow(ws_.x, n * c.hidden_size);
  Grow(ws_.normed, n * c.hidden_size);
  Grow(ws_.q, n * c.q_size());
  Grow(ws_.k, n * c.kv_size());
  Grow(ws_.v, n * c.kv_size());
  Grow(ws_.attn, n * c.q_size());
  Grow(ws_.branch, c.sandwich_norms ? n * c.hidden_size : 0);
  // Experts run one token at a time.
  const std::int64_t ffn_rows = c.is_moe() ? 1 : n;
  Grow(ws_.gate, ffn_rows * c.intermediate_size);
  Grow(ws_.expert_out, c.is_moe() ? c.hidden_size : 0);
  Grow(ws_.router, n * c.num_experts);
  Grow(ws_.cos, n * c.head_dim / 2);
  Grow(ws_.sin, n * c.head_dim / 2);
  Grow(ws_.local_cos, local_rope_ ? n * c.head_dim / 2 : 0);
  Grow(ws_.local_sin, local_rope_ ? n * c.head_dim / 2 : 0);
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

template <typename Fn>
void DecoderLM::ForTokens(std::int64_t n, const Fn& fn) {
  // A dispatch costs about as much as a couple of tokens' share of a loop.
  constexpr std::int64_t kGrain = 4;
  if (pool_ == nullptr || n < 2 * kGrain) {
    fn(std::int64_t{0}, n);
  } else {
    pool_->ParallelFor(0, n, kGrain, fn);
  }
}

void DecoderLM::Mul(const WeightMatrix& w, const float* x, std::int64_t n, float* y,
                    bool accumulate) {
  MatMul(w, x, n, y, pool_, ws_.quantized_input, accumulate);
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
  if (static_cast<std::int64_t>(logits.size()) != num_logits * output_size()) {
    return InvalidArgumentError("Forward: logits must hold " +
                                std::to_string(num_logits * output_size()) + " floats");
  }
  if (cache.num_layers() != c.num_layers || cache.kv_size() != c.kv_size()) {
    return InvalidArgumentError("Forward: cache was made for a different model");
  }
  const std::int64_t start = cache.size();
  RML_RETURN_IF_ERROR(cache.Extend(n));
  Reserve(n);

  const std::int64_t hidden = c.hidden_size;
  float* x = ws_.x.data();
  for (std::int64_t i = 0; i < n; ++i) {
    DequantizeRow(embedding_, tokens[Size(i)], {x + i * hidden, Size(hidden)});
  }
  if (c.embedding_scale != 1.0f) {
    for (std::int64_t j = 0; j < n * hidden; ++j) x[j] *= c.embedding_scale;
  }
  const std::int64_t half = c.head_dim / 2;
  for (std::int64_t i = 0; i < n; ++i) {
    rope_.Angles(start + i, {ws_.cos.data() + i * half, Size(half)},
                 {ws_.sin.data() + i * half, Size(half)});
    if (local_rope_) {
      local_rope_->Angles(start + i, {ws_.local_cos.data() + i * half, Size(half)},
                          {ws_.local_sin.data() + i * half, Size(half)});
    }
  }

  const auto normalize = [&](const std::vector<float>& weight, std::int64_t from) {
    ForTokens(n - from, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t i = lo; i < hi; ++i) {
        RmsNorm(x + (from + i) * hidden, weight.data(), hidden, c.rms_norm_eps,
                ws_.normed.data() + i * hidden);
      }
    });
  };
  for (std::int64_t l = 0; l < c.num_layers; ++l) {
    const Layer& layer = layers_[Size(l)];
    // Of tokens without logits, the last layer only has to leave keys and values.
    const std::int64_t from = l + 1 == c.num_layers ? n - num_logits : 0;
    normalize(layer.attn_norm, 0);
    Residual(from, n, layer.post_attn_norm,
             [&](float* out) { Attention(layer, l, n, from, start, cache, out); });

    normalize(layer.ffn_norm, from);
    Residual(from, n, layer.post_ffn_norm, [&](float* out) {
      if (c.is_moe()) {
        MoeFfn(layer, n - from, out);
      } else {
        DenseFfn(layer, n - from, out);
      }
    });
  }

  normalize(output_norm_, n - num_logits);
  Mul(output_, ws_.normed.data(), num_logits, logits.data());
  return OkStatus();
}

template <typename Block>
void DecoderLM::Residual(std::int64_t from, std::int64_t n, const std::vector<float>& post_norm,
                         Block block) {
  const std::int64_t size = (n - from) * config_.hidden_size;
  float* x = ws_.x.data() + from * config_.hidden_size;
  if (!config_.sandwich_norms) {
    block(x);
    return;
  }
  float* branch = ws_.branch.data();
  std::fill(branch, branch + size, 0.0f);
  block(branch);
  NormEach(branch, n - from, post_norm, config_.rms_norm_eps);
  for (std::int64_t j = 0; j < size; ++j) x[j] += branch[j];
}

void DecoderLM::Attention(const Layer& layer, std::int64_t l, std::int64_t n, std::int64_t from,
                          std::int64_t start, KvCache& cache, float* out) {
  const ModelConfig& c = config_;
  const std::int64_t head_dim = c.head_dim;
  const std::int64_t half = head_dim / 2;
  float* q = ws_.q.data();
  float* k = ws_.k.data();
  float* v = ws_.v.data();
  const WeightMatrix* qkv[] = {&layer.q, &layer.k, &layer.v};
  float* qkv_out[] = {q, k, v};
  MatMulMany(qkv, ws_.normed.data(), n, qkv_out, pool_, ws_.quantized_input);
  const bool sliding = c.IsSlidingLayer(l);
  const bool local = sliding && local_rope_.has_value();
  const Rope& rope = local ? *local_rope_ : rope_;
  const float* all_cos = local ? ws_.local_cos.data() : ws_.cos.data();
  const float* all_sin = local ? ws_.local_sin.data() : ws_.sin.data();
  ForTokens(n, [&](std::int64_t lo, std::int64_t hi) {
    for (std::int64_t i = lo; i < hi; ++i) {
      float* qi = q + i * c.q_size();
      float* ki = k + i * c.kv_size();
      float* vi = v + i * c.kv_size();
      AddBias(qi, 1, layer.q_bias);
      AddBias(ki, 1, layer.k_bias);
      AddBias(vi, 1, layer.v_bias);
      if (c.qk_norm) {
        NormEach(qi, c.qk_norm_whole ? 1 : c.num_heads, layer.q_norm, c.rms_norm_eps);
        NormEach(ki, c.qk_norm_whole ? 1 : c.num_kv_heads, layer.k_norm, c.rms_norm_eps);
      }
      const std::span<const float> cos(all_cos + i * half, Size(half));
      const std::span<const float> sin(all_sin + i * half, Size(half));
      rope.Apply(qi, c.num_heads, cos, sin);
      rope.Apply(ki, c.num_kv_heads, cos, sin);
      cache.Store(l, start + i, ki, vi);
    }
  });

  const AttentionShape shape{
      c.num_heads, c.num_kv_heads, head_dim, sliding ? c.sliding_window : std::nullopt,
      c.attention_scale.value_or(1.0f / std::sqrt(static_cast<float>(head_dim)))};
  Attend(shape, cache, l, q + from * c.q_size(), n - from, start + from, ws_.attn.data(), pool_);
  Mul(layer.o, ws_.attn.data(), n - from, out, /*accumulate=*/true);
}

void DecoderLM::DenseFfn(const Layer& layer, std::int64_t n, float* out) {
  MatMulGlu(layer.gate, layer.up, config_.activation, ws_.normed.data(), n, ws_.gate.data(), pool_,
            ws_.quantized_input);
  Mul(layer.down, ws_.gate.data(), n, out, /*accumulate=*/true);
}

void DecoderLM::MoeFfn(const Layer& layer, std::int64_t n, float* out_rows) {
  const ModelConfig& c = config_;
  const std::int64_t hidden = c.hidden_size;
  const std::int64_t num_experts = c.num_experts;
  const std::int64_t top_k = c.num_experts_per_token;
  Mul(layer.router, ws_.normed.data(), n, ws_.router.data());
  // Expert ids and weights for one token; the expert count is small.
  constexpr std::int64_t kMaxExperts = 256;
  RML_CHECK(num_experts <= kMaxExperts, "too many experts");
  std::int64_t chosen[kMaxExperts];
  float* down_out = ws_.expert_out.data();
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
    float* out = out_rows + i * hidden;
    for (std::int64_t s = 0; s < top_k; ++s) {
      const std::size_t e = Size(chosen[s]);
      const float weight = c.normalize_expert_weights ? probs[e] / total : probs[e];
      MatMulGlu(layer.expert_gate[e], layer.expert_up[e], c.activation, xi, 1, ws_.gate.data(),
                pool_, ws_.quantized_input);
      Mul(layer.expert_down[e], ws_.gate.data(), 1, down_out);
      for (std::int64_t d = 0; d < hidden; ++d) out[d] += weight * down_out[d];
    }
  }
}

}  // namespace rml::llm

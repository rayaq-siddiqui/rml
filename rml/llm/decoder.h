#ifndef RML_LLM_DECODER_H_
#define RML_LLM_DECODER_H_

// A decoder-only transformer: the forward pass from token ids to next-token
// logits.
// https://rayaq.ca/ml-models/decoder-only-llm
// https://rayaq.ca/ml-models/attention
// https://rayaq.ca/ml-models/mixture-of-experts
//
// Each block is pre-norm:
//
//   x += o_proj(attention(rope(q(norm(x))), rope(k(norm(x))), v(norm(x))))
//   x += ffn(norm(x))
//
// where attention is causal, grouped-query (num_heads / num_kv_heads query
// heads share each key/value head), optionally limited to a sliding window,
// and reads every earlier position's keys and values from the KV cache. The
// FFN is SwiGLU, either one dense network or a router picking the top-k of
// several expert networks per token and mixing their outputs.
//
// The forward pass allocates only when a call needs more scratch space than
// any call before it, so token-by-token decoding after a prefill does not
// allocate.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/io/gguf.h"
#include "rml/llm/config.h"
#include "rml/llm/kernels.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/rope.h"
#include "rml/llm/tokenizer.h"
#include "rml/llm/weight_source.h"

namespace rml::llm {

class DecoderLM {
 public:
  // A .gguf file, or a Hugging Face directory holding config.json and
  // safetensors weights.
  static Expected<DecoderLM> Load(const std::string& path);
  static Expected<DecoderLM> FromGguf(io::GgufReader gguf);
  static Expected<DecoderLM> FromHf(const std::string& directory);
  // Checks every tensor the config calls for is present with the right shape.
  static Expected<DecoderLM> Create(ModelConfig config, WeightSource weights, RopeStyle style);

  const ModelConfig& config() const { return config_; }
  const WeightSource& weights() const { return weights_; }
  // Defaults to ThreadPool::Default(); nullptr runs on the calling thread.
  void set_thread_pool(ThreadPool* pool) { pool_ = pool; }

  // f16 entries by default: half the memory, and logits within about 1e-2
  // of an f32 cache's. kI8 takes about half again, at a few percent.
  Expected<KvCache> NewCache(std::int64_t max_tokens, DType dtype = DType::kF16) const;

  // Runs `tokens` at positions cache.size() onward, appending their keys and
  // values to `cache`. Writes the last token's vocab_size logits, or every
  // token's (row-major, tokens.size() * vocab_size) when `all_logits`.
  // InvalidArgument for an empty input, an out-of-range id or a wrongly sized
  // `logits`; OutOfRange, changing nothing, when the cache is full.
  Status Forward(std::span<const TokenId> tokens, KvCache& cache, std::span<float> logits,
                 bool all_logits = false);

 private:
  struct Layer {
    std::vector<float> attn_norm;
    std::vector<float> ffn_norm;
    WeightMatrix q, k, v, o;
    std::vector<float> q_bias, k_bias, v_bias;
    std::vector<float> q_norm, k_norm;
    WeightMatrix gate, up, down;
    WeightMatrix router;
    std::vector<WeightMatrix> expert_gate, expert_up, expert_down;
  };

  // Scratch buffers, grown to the largest call so far.
  struct Workspace {
    std::vector<float> x, normed, q, k, v, attn;
    std::vector<float> gate, expert_out;
    std::vector<float> router;
    std::vector<float> cos, sin;
    std::vector<std::byte> quantized_input;  // Activations as int8 blocks.
  };

  DecoderLM(ModelConfig config, WeightSource weights, Rope rope)
      : config_(std::move(config)), weights_(std::move(weights)), rope_(std::move(rope)) {}

  Status LoadLayers();
  void Reserve(std::int64_t n);
  void Attention(const Layer& layer, std::int64_t l, std::int64_t n, std::int64_t start,
                 KvCache& cache);
  void DenseFfn(const Layer& layer, std::int64_t n);
  // MatMul with this model's pool and quantized-input scratch.
  void Mul(const WeightMatrix& w, const float* x, std::int64_t n, float* y,
           bool accumulate = false);
  void MoeFfn(const Layer& layer, std::int64_t n);

  ModelConfig config_;
  WeightSource weights_;
  Rope rope_;
  WeightMatrix embedding_;
  WeightMatrix output_;
  std::vector<float> output_norm_;
  std::vector<Layer> layers_;
  ThreadPool* pool_ = &ThreadPool::Default();
  Workspace ws_;
};

}  // namespace rml::llm

#endif  // RML_LLM_DECODER_H_

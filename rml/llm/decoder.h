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
// FFN is a gated network (SwiGLU or GeGLU), either one dense network or a
// router picking the top-k of several expert networks per token and mixing
// their outputs. Gemma adds "sandwich" norms, normalizing each branch's
// output too before the residual add: x += norm(o_proj(...)).
//
// The forward pass allocates only when a call needs more scratch space than
// any call before it, so token-by-token decoding after a prefill does not
// allocate.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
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
  // Bytes of all the matrices a token passes through.
  std::int64_t WeightBytes() const;
  // Tells weights apart: a hash of the shapes and of samples of every matrix.
  std::uint64_t Fingerprint() const;
  ThreadPool* thread_pool() const { return pool_; }
  // Defaults to ThreadPool::Default(); nullptr runs on the calling thread.
  void set_thread_pool(ThreadPool* pool) { pool_ = pool; }

  // f16 entries by default: half the memory, and logits within about 1e-2
  // of an f32 cache's. kI8 takes about half again, at a few percent.
  Expected<KvCache> NewCache(std::int64_t max_tokens, DType dtype = DType::kF16) const;

  // A coarser, smaller copy of this model that guesses its next tokens for
  // ModelDrafter (rml/llm/draft.h): Q8_0 matrices are requantized to four bits
  // in memory, and logits cover only the likelier part of a large vocabulary.
  // Weights of other types are shared.
  DecoderLM DraftCopy() const;
  // Logits per position, normally vocab_size; output i is token OutputToken(i).
  std::int64_t output_size() const { return output_.rows; }
  TokenId OutputToken(std::int64_t i) const {
    return static_cast<TokenId>(i < output_gap_begin_ ? i : i + config_.vocab_size - output_.rows);
  }

  // Runs `tokens` at positions cache.size() onward, appending their keys and
  // values to `cache`. Writes the last token's output_size() logits, or every
  // token's (row-major, tokens.size() * output_size()) when `all_logits`.
  // InvalidArgument for an empty input, an out-of-range id or a wrongly sized
  // `logits`; OutOfRange, changing nothing, when the cache is full.
  Status Forward(std::span<const TokenId> tokens, KvCache& cache, std::span<float> logits,
                 bool all_logits = false);

 private:
  struct Layer {
    std::vector<float> attn_norm;
    std::vector<float> ffn_norm;
    std::vector<float> post_attn_norm, post_ffn_norm;  // Sandwich norms.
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
    std::vector<float> branch;  // A block's output before its sandwich norm.
    std::vector<float> gate, expert_out;
    std::vector<float> router;
    std::vector<float> cos, sin;
    std::vector<float> local_cos, local_sin;
    std::vector<std::byte> quantized_input;  // Activations as int8 blocks.
  };

  DecoderLM(ModelConfig config, WeightSource weights, Rope rope, std::optional<Rope> local_rope)
      : config_(std::move(config)),
        weights_(std::move(weights)),
        rope_(std::move(rope)),
        local_rope_(std::move(local_rope)) {}

  Status LoadLayers();
  void Reserve(std::int64_t n);
  // Each block adds its output into `out`. Attention stores the keys and values
  // of all `n` tokens and gives the output of those numbered `from` on.
  void Attention(const Layer& layer, std::int64_t l, std::int64_t n, std::int64_t from,
                 std::int64_t start, KvCache& cache, float* out);
  void DenseFfn(const Layer& layer, std::int64_t n, float* out);
  // Runs fn(lo, hi) over ranges of `n` tokens, on the pool if they are many.
  template <typename Fn>
  void ForTokens(std::int64_t n, const Fn& fn);
  // MatMul with this model's pool and quantized-input scratch.
  void Mul(const WeightMatrix& w, const float* x, std::int64_t n, float* y,
           bool accumulate = false);
  void MoeFfn(const Layer& layer, std::int64_t n, float* out);
  // Runs `block` and adds its output to the residual stream of tokens
  // [from, n), through
  // `post_norm` when the model has sandwich norms.
  template <typename Block>
  void Residual(std::int64_t from, std::int64_t n, const std::vector<float>& post_norm,
                Block block);

  ModelConfig config_;
  WeightSource weights_;
  Rope rope_;
  std::optional<Rope> local_rope_;  // For sliding layers, when they differ.
  WeightMatrix embedding_;
  WeightMatrix output_;
  std::vector<float> output_norm_;
  // Outputs from here on stand for the vocabulary's last tokens.
  std::int64_t output_gap_begin_ = 0;
  std::vector<Layer> layers_;
  std::shared_ptr<const std::vector<std::vector<std::byte>>> owned_;  // DraftCopy's weights.
  ThreadPool* pool_ = &ThreadPool::Default();
  Workspace ws_;
};

}  // namespace rml::llm

#endif  // RML_LLM_DECODER_H_

#ifndef EXAMPLES_CHAR_GPT_CHAR_GPT_H_
#define EXAMPLES_CHAR_GPT_CHAR_GPT_H_

// A character-level GPT: token and learned position embeddings, a stack of
// pre-norm causal Transformer blocks, a final LayerNorm and a linear head
// predicting the next character.
// https://rayaq.ca/ml-models/decoder-only-llm
// https://rayaq.ca/ml-models/autoregressive-models

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"
#include "rml/nn/embedding.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/nn/normalization.h"
#include "rml/nn/transformer.h"
#include "rml/random/philox.h"

namespace rml::examples {

// A few kilobytes of built-in text, so the example needs no download.
std::string_view TinyCorpus();

// Maps each distinct byte of a text to an id, in sorted byte order.
class CharVocab {
 public:
  explicit CharVocab(std::string_view text);

  std::int64_t size() const { return static_cast<std::int64_t>(chars_.size()); }
  // Bytes not in the vocabulary are an error (RML_CHECK).
  std::vector<std::int32_t> Encode(std::string_view text) const;
  std::string Decode(const std::vector<std::int32_t>& ids) const;

 private:
  std::string chars_;
  std::int32_t ids_[256];
};

struct CharGptConfig {
  std::int64_t vocab_size = 0;
  std::int64_t block_size = 128;
  // The defaults give about 10.7M parameters.
  std::int64_t embed_dim = 384;
  std::int64_t num_heads = 6;
  std::int64_t num_layers = 6;
};

class CharGpt : public nn::Module {
 public:
  CharGpt(const CharGptConfig& config, random::Generator& gen);

  // ids is i32 [batch, time] with time <= block_size; returns logits
  // [batch, time, vocab_size].
  autograd::Variable Forward(const Tensor& ids);

  // Extends `prompt` by `num_tokens` sampled characters, conditioning on at
  // most the last block_size of them. temperature 0 picks the argmax.
  std::vector<std::int32_t> Generate(std::vector<std::int32_t> prompt, std::int64_t num_tokens,
                                     float temperature, random::Generator& gen);

  const CharGptConfig& config() const { return config_; }

 private:
  CharGptConfig config_;
  std::shared_ptr<nn::Embedding> token_embedding_;
  std::shared_ptr<nn::Embedding> position_embedding_;
  std::vector<std::shared_ptr<nn::TransformerBlock>> blocks_;
  std::shared_ptr<nn::LayerNorm> final_norm_;
  std::shared_ptr<nn::Linear> head_;
};

struct TrainOptions {
  // About half an hour at the default size on a laptop CPU with this
  // stage's portable GEMM; the loss falls visibly within the first 20.
  std::int64_t steps = 200;
  std::int64_t batch_size = 16;
  float lr = 1e-3f;
  std::int64_t warmup_steps = 100;
  float max_grad_norm = 1.0f;
  std::uint64_t seed = 0;
  // Called after every step with the step index and its loss, if set.
  std::function<void(std::int64_t step, float loss)> on_step;
};

struct TrainResult {
  std::vector<float> losses;  // Training loss at every step.
};

// Trains on random block_size windows of `tokens`; the same seed draws the
// same windows.
TrainResult TrainCharGpt(CharGpt& model, const std::vector<std::int32_t>& tokens,
                         const TrainOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_CHAR_GPT_CHAR_GPT_H_

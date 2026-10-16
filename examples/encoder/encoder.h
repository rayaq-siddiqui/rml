#ifndef EXAMPLES_ENCODER_ENCODER_H_
#define EXAMPLES_ENCODER_ENCODER_H_

// An encoder-only transformer pretrained by masked-token prediction, next to
// the same network with a causal mask.
// https://rayaq.ca/ml-models/encoder-only
//
// The data are palindromes: the token at position i always equals the one at
// length - 1 - i. Hide one token behind [MASK] and the answer sits in its
// mirror, which for the first half of the sequence lies to the right. An
// encoder attends both ways and recovers every position; a decoder-style
// causal mask lets position i see only 0..i, so in the first half it can only
// guess. Bidirectional context is what BERT-style encoders trade generation
// for.

#include <cstdint>
#include <memory>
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

inline constexpr std::int32_t kNumSymbols = 8;
inline constexpr std::int32_t kMaskToken = kNumSymbols;
inline constexpr std::int32_t kIgnoreTarget = -100;

struct MaskedPalindromes {
  Tensor tokens;           // i32 [n, length]: symbols, with kMaskToken where hidden.
  Tensor targets;          // i32 [n, length]: the hidden symbol, kIgnoreTarget elsewhere.
  Tensor masked_position;  // i32 [n]: which position was hidden.
};

// n palindromes of even `length` over kNumSymbols symbols, each with one
// uniformly chosen position to predict. That position holds kMaskToken, or
// with `bert_corruption` follows BERT's recipe: kMaskToken 80% of the time, a
// random symbol 10% and the symbol left unchanged 10%, so the model also
// learns to check tokens it can see against their context.
MaskedPalindromes MakeMaskedPalindromes(std::int64_t n, std::int64_t length, std::uint64_t seed,
                                        bool bert_corruption = false);

struct EncoderConfig {
  std::int64_t length = 12;
  std::int64_t embed_dim = 32;
  std::int64_t num_heads = 4;
  std::int64_t num_layers = 2;
  bool causal = false;
};

// Token and position embeddings, transformer blocks and a per-position head
// over the symbols.
class TextEncoder : public nn::Module {
 public:
  TextEncoder(const EncoderConfig& config, random::Generator& gen);

  // tokens i32 [n, length] to the final hidden states [n, length, embed_dim].
  autograd::Variable Encode(const Tensor& tokens);
  // tokens to symbol logits [n, length, kNumSymbols].
  autograd::Variable Forward(const Tensor& tokens);

  const EncoderConfig& config() const { return config_; }

 private:
  EncoderConfig config_;
  std::shared_ptr<nn::Embedding> token_embedding_;
  autograd::Variable position_embedding_;
  std::vector<std::shared_ptr<nn::TransformerBlock>> blocks_;
  std::shared_ptr<nn::LayerNorm> final_norm_;
  std::shared_ptr<nn::Linear> head_;
};

struct PretrainOptions {
  std::int64_t train_size = 8000;
  std::int64_t test_size = 2000;
  std::int64_t epochs = 4;
  std::int64_t batch_size = 64;
  float lr = 3e-3f;
  bool bert_corruption = true;
  std::uint64_t seed = 0;
};

struct MaskedAccuracy {
  float first_half = 0;   // Masked position in 0 .. length/2 - 1.
  float second_half = 0;  // Masked position in length/2 .. length - 1.
};

// Trains `model` on masked palindromes; returns the mean loss per epoch.
std::vector<float> PretrainMaskedLm(TextEncoder& model, const PretrainOptions& options);

MaskedAccuracy EvaluateMaskedLm(TextEncoder& model, const MaskedPalindromes& data);

struct EncoderResult {
  std::vector<float> encoder_loss;
  std::vector<float> causal_loss;
  MaskedAccuracy encoder;
  MaskedAccuracy causal;
  std::int64_t parameters = 0;
};

// Pretrains an encoder and a causal twin of the same size on the same data.
EncoderResult CompareEncoderAndCausal(const PretrainOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_ENCODER_ENCODER_H_

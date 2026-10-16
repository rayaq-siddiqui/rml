#include "examples/encoder/encoder.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/classification.h"
#include "rml/nn/embedding.h"
#include "rml/nn/linear.h"
#include "rml/nn/normalization.h"
#include "rml/nn/transformer.h"
#include "rml/optim/adam.h"
#include "rml/optim/schedule.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {

using autograd::Variable;

MaskedPalindromes MakeMaskedPalindromes(std::int64_t n, std::int64_t length, std::uint64_t seed,
                                        bool bert_corruption) {
  RML_CHECK(n > 0 && length > 0 && length % 2 == 0, "length must be positive and even");
  random::Generator gen(seed, /*stream=*/24);
  MaskedPalindromes data{.tokens = Tensor::Empty(Shape{n, length}, DType::kI32),
                         .targets = Tensor::Full(Shape{n, length}, kIgnoreTarget, DType::kI32),
                         .masked_position = Tensor::Empty(Shape{n}, DType::kI32)};
  std::int32_t* tokens = data.tokens.data<std::int32_t>();
  std::int32_t* targets = data.targets.data<std::int32_t>();
  for (std::int64_t i = 0; i < n; ++i) {
    std::int32_t* row = tokens + i * length;
    for (std::int64_t t = 0; t < length / 2; ++t) {
      row[t] = static_cast<std::int32_t>(gen.UniformInt(kNumSymbols));
      row[length - 1 - t] = row[t];
    }
    const auto masked =
        static_cast<std::int64_t>(gen.UniformInt(static_cast<std::uint64_t>(length)));
    targets[i * length + masked] = row[masked];
    const float u = bert_corruption ? gen.NextFloat() : 0.0f;
    if (u < 0.8f) {
      row[masked] = kMaskToken;
    } else if (u < 0.9f) {
      row[masked] = static_cast<std::int32_t>(gen.UniformInt(kNumSymbols));
    }
    data.masked_position.data<std::int32_t>()[i] = static_cast<std::int32_t>(masked);
  }
  return data;
}

TextEncoder::TextEncoder(const EncoderConfig& config, random::Generator& gen) : config_(config) {
  const std::int64_t d = config.embed_dim;
  token_embedding_ = RegisterModule(
      "token_embedding", std::make_shared<nn::Embedding>(kNumSymbols + 1, d, gen, 0.02f));
  position_embedding_ = RegisterParameter("position_embedding",
                                          random::Normal(Shape{config.length, d}, gen, 0, 0.02f));
  for (std::int64_t i = 0; i < config.num_layers; ++i) {
    blocks_.push_back(RegisterModule(
        "block" + std::to_string(i),
        std::make_shared<nn::TransformerBlock>(
            d, config.num_heads, gen, nn::TransformerBlockOptions{.causal = config.causal})));
  }
  final_norm_ = RegisterModule("final_norm", std::make_shared<nn::LayerNorm>(d));
  head_ = RegisterModule("head", std::make_shared<nn::Linear>(d, kNumSymbols, gen));
}

Variable TextEncoder::Encode(const Tensor& tokens) {
  RML_CHECK(tokens.rank() == 2 && tokens.shape()[1] == config_.length,
            "tokens must be [n, length]");
  Variable x = autograd::Add(token_embedding_->Forward(tokens), position_embedding_);
  for (const auto& block : blocks_) x = block->Forward(x);
  return final_norm_->Forward(x);
}

Variable TextEncoder::Forward(const Tensor& tokens) { return head_->Forward(Encode(tokens)); }

std::vector<float> PretrainMaskedLm(TextEncoder& model, const PretrainOptions& options) {
  const MaskedPalindromes train = MakeMaskedPalindromes(options.train_size, model.config().length,
                                                        options.seed * 2, options.bert_corruption);
  optim::AdamW optimizer(model.Parameters(), {.lr = options.lr});
  data::TensorDataset dataset({train.tokens, train.targets});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});
  const std::int64_t total_steps = options.epochs * loader.num_batches();
  std::int64_t step = 0;
  std::vector<float> epoch_loss;
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    loader.StartEpoch(epoch);
    double loss_sum = 0;
    std::int64_t batches = 0;
    while (loader.Next(batch)) {
      optimizer.set_lr(optim::WarmupCosine(step++, options.lr, total_steps / 20, total_steps));
      optimizer.ZeroGrad();
      // Only the masked position has a target, so the loss is a mean over
      // one prediction per sequence.
      const Variable loss = losses::CrossEntropyWithLogits(model.Forward(batch[0]), batch[1],
                                                           {.ignore_index = kIgnoreTarget});
      loss.Backward();
      optimizer.Step();
      loss_sum += loss.Item();
      ++batches;
    }
    epoch_loss.push_back(static_cast<float>(loss_sum / static_cast<double>(batches)));
  }
  return epoch_loss;
}

MaskedAccuracy EvaluateMaskedLm(TextEncoder& model, const MaskedPalindromes& data) {
  autograd::NoGradGuard no_grad;
  const Tensor predicted = ArgMax(model.Forward(data.tokens).value(), -1);
  const std::int64_t n = data.tokens.shape()[0];
  const std::int64_t length = data.tokens.shape()[1];
  std::int64_t correct[2] = {0, 0};
  std::int64_t total[2] = {0, 0};
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t t = data.masked_position.data<std::int32_t>()[i];
    const std::int64_t half = t < length / 2 ? 0 : 1;
    ++total[half];
    correct[half] += predicted.data<std::int32_t>()[i * length + t] ==
                     data.targets.data<std::int32_t>()[i * length + t];
  }
  auto fraction = [](std::int64_t a, std::int64_t b) {
    return b > 0 ? static_cast<float>(a) / static_cast<float>(b) : 0.0f;
  };
  return {.first_half = fraction(correct[0], total[0]),
          .second_half = fraction(correct[1], total[1])};
}

EncoderResult CompareEncoderAndCausal(const PretrainOptions& options) {
  EncoderResult result;
  const EncoderConfig encoder_config;
  const MaskedPalindromes test =
      MakeMaskedPalindromes(options.test_size, encoder_config.length, options.seed * 2 + 1);
  {
    random::Generator init(options.seed, /*stream=*/25);
    TextEncoder encoder(encoder_config, init);
    result.parameters = encoder.NumParameters();
    result.encoder_loss = PretrainMaskedLm(encoder, options);
    result.encoder = EvaluateMaskedLm(encoder, test);
  }
  {
    random::Generator init(options.seed, /*stream=*/25);
    EncoderConfig causal_config = encoder_config;
    causal_config.causal = true;
    TextEncoder causal(causal_config, init);
    result.causal_loss = PretrainMaskedLm(causal, options);
    result.causal = EvaluateMaskedLm(causal, test);
  }
  return result;
}

}  // namespace rml::examples

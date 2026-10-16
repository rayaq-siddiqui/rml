#include "examples/char_gpt/char_gpt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/losses/classification.h"
#include "rml/nn/embedding.h"
#include "rml/nn/linear.h"
#include "rml/nn/normalization.h"
#include "rml/nn/transformer.h"
#include "rml/optim/adam.h"
#include "rml/optim/clip.h"
#include "rml/optim/schedule.h"
#include "rml/random/philox.h"

namespace rml::examples {

using autograd::Variable;

CharVocab::CharVocab(std::string_view text) {
  bool present[256] = {};
  for (char c : text) present[static_cast<unsigned char>(c)] = true;
  for (int b = 0; b < 256; ++b) {
    ids_[b] = -1;
    if (present[b]) {
      ids_[b] = static_cast<std::int32_t>(chars_.size());
      chars_.push_back(static_cast<char>(b));
    }
  }
}

std::vector<std::int32_t> CharVocab::Encode(std::string_view text) const {
  std::vector<std::int32_t> ids;
  ids.reserve(text.size());
  for (char c : text) {
    const std::int32_t id = ids_[static_cast<unsigned char>(c)];
    RML_CHECK(id >= 0, "character not in the vocabulary");
    ids.push_back(id);
  }
  return ids;
}

std::string CharVocab::Decode(const std::vector<std::int32_t>& ids) const {
  std::string text;
  for (std::int32_t id : ids) {
    RML_CHECK(id >= 0 && id < size(), "id out of the vocabulary");
    text.push_back(chars_[static_cast<std::size_t>(id)]);
  }
  return text;
}

CharGpt::CharGpt(const CharGptConfig& config, random::Generator& gen) : config_(config) {
  RML_CHECK(config.vocab_size > 0, "vocab_size must be set");
  token_embedding_ = RegisterModule(
      "token_embedding", std::make_shared<nn::Embedding>(config.vocab_size, config.embed_dim, gen,
                                                         /*stddev=*/0.02f));
  position_embedding_ = RegisterModule(
      "position_embedding",
      std::make_shared<nn::Embedding>(config.block_size, config.embed_dim, gen, /*stddev=*/0.02f));
  for (std::int64_t i = 0; i < config.num_layers; ++i) {
    blocks_.push_back(RegisterModule(
        "blocks." + std::to_string(i),
        std::make_shared<nn::TransformerBlock>(config.embed_dim, config.num_heads, gen)));
  }
  final_norm_ = RegisterModule("final_norm", std::make_shared<nn::LayerNorm>(config.embed_dim));
  head_ = RegisterModule("head",
                         std::make_shared<nn::Linear>(config.embed_dim, config.vocab_size, gen));
}

Variable CharGpt::Forward(const Tensor& ids) {
  RML_CHECK(ids.rank() == 2 && ids.dtype() == DType::kI32, "ids must be i32 [batch, time]");
  const std::int64_t time = ids.dim(1);
  RML_CHECK(time <= config_.block_size, "sequence longer than block_size");
  Tensor positions = Tensor::Empty(Shape{time}, DType::kI32);
  for (std::int64_t t = 0; t < time; ++t) {
    positions.data<std::int32_t>()[t] = static_cast<std::int32_t>(t);
  }
  Variable x =
      autograd::Add(token_embedding_->Forward(ids), position_embedding_->Forward(positions));
  for (const auto& block : blocks_) x = block->Forward(x);
  return head_->Forward(final_norm_->Forward(x));
}

std::vector<std::int32_t> CharGpt::Generate(std::vector<std::int32_t> prompt,
                                            std::int64_t num_tokens, float temperature,
                                            random::Generator& gen) {
  RML_CHECK(!prompt.empty(), "Generate needs a non-empty prompt");
  autograd::NoGradGuard no_grad;
  for (std::int64_t n = 0; n < num_tokens; ++n) {
    const std::int64_t context =
        std::min<std::int64_t>(static_cast<std::int64_t>(prompt.size()), config_.block_size);
    Tensor ids = Tensor::Empty(Shape{1, context}, DType::kI32);
    std::copy(prompt.end() - context, prompt.end(), ids.data<std::int32_t>());
    const Tensor logits = Forward(ids).value().Select(1, context - 1).Contiguous();
    const float* row = logits.data<float>();
    const std::int64_t vocab = config_.vocab_size;
    std::int32_t next = 0;
    if (temperature <= 0) {
      next = static_cast<std::int32_t>(std::max_element(row, row + vocab) - row);
    } else {
      // Sample from softmax(logits / temperature) by inverting the CDF.
      const float max_logit = *std::max_element(row, row + vocab);
      std::vector<double> weights(static_cast<std::size_t>(vocab));
      double total = 0;
      for (std::int64_t v = 0; v < vocab; ++v) {
        weights[static_cast<std::size_t>(v)] = std::exp((row[v] - max_logit) / temperature);
        total += weights[static_cast<std::size_t>(v)];
      }
      double u = gen.NextDouble() * total;
      next = static_cast<std::int32_t>(vocab - 1);
      for (std::int64_t v = 0; v < vocab; ++v) {
        u -= weights[static_cast<std::size_t>(v)];
        if (u < 0) {
          next = static_cast<std::int32_t>(v);
          break;
        }
      }
    }
    prompt.push_back(next);
  }
  return prompt;
}

TrainResult TrainCharGpt(CharGpt& model, const std::vector<std::int32_t>& tokens,
                         const TrainOptions& options) {
  const std::int64_t block = model.config().block_size;
  RML_CHECK(static_cast<std::int64_t>(tokens.size()) > block, "text shorter than one block");
  RML_CHECK(options.steps > 0, "steps must be positive");
  const std::int64_t warmup = std::min(options.warmup_steps, options.steps - 1);
  const std::uint64_t num_starts = tokens.size() - static_cast<std::size_t>(block);
  random::Generator gen(options.seed, /*stream=*/3);
  optim::AdamW optimizer(model.Parameters(), {.lr = options.lr, .weight_decay = 0.1f});
  const std::vector<Variable> params = model.Parameters();
  model.Train();

  TrainResult result;
  Tensor inputs = Tensor::Empty(Shape{options.batch_size, block}, DType::kI32);
  Tensor targets = Tensor::Empty(Shape{options.batch_size, block}, DType::kI32);
  for (std::int64_t step = 0; step < options.steps; ++step) {
    for (std::int64_t b = 0; b < options.batch_size; ++b) {
      const std::size_t start = gen.UniformInt(num_starts);
      std::copy_n(tokens.begin() + static_cast<std::ptrdiff_t>(start), block,
                  inputs.data<std::int32_t>() + b * block);
      std::copy_n(tokens.begin() + static_cast<std::ptrdiff_t>(start) + 1, block,
                  targets.data<std::int32_t>() + b * block);
    }
    optimizer.set_lr(optim::WarmupCosine(step, options.lr, warmup, options.steps, options.lr / 10));
    optimizer.ZeroGrad();
    const Variable loss = losses::CrossEntropyWithLogits(model.Forward(inputs), targets);
    loss.Backward();
    optim::ClipGradNorm(params, options.max_grad_norm);
    optimizer.Step();
    result.losses.push_back(loss.Item());
    if (options.on_step) options.on_step(step, result.losses.back());
  }
  model.Eval();
  return result;
}

}  // namespace rml::examples

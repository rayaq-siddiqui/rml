#include "examples/vit/vit.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "examples/cnn/cnn.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/classification.h"
#include "rml/nn/linear.h"
#include "rml/nn/normalization.h"
#include "rml/nn/transformer.h"
#include "rml/optim/adam.h"
#include "rml/optim/schedule.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

float Accuracy(VisionTransformer& model, const Tensor& patches, const Tensor& labels) {
  autograd::NoGradGuard no_grad;
  const Tensor predicted = ArgMax(model.Forward(patches).value(), -1);
  const std::int64_t n = labels.numel();
  std::int64_t correct = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    correct += predicted.data<std::int32_t>()[i] == labels.data<std::int32_t>()[i];
  }
  return static_cast<float>(correct) / static_cast<float>(n);
}

std::vector<float> Train(VisionTransformer& model, const Tensor& patches, const Tensor& labels,
                         const VitOptions& options) {
  optim::AdamW optimizer(model.Parameters(), {.lr = options.lr});
  data::TensorDataset dataset({patches, labels});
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
      const Variable loss = losses::CrossEntropyWithLogits(model.Forward(batch[0]), batch[1]);
      loss.Backward();
      optimizer.Step();
      loss_sum += loss.Item();
      ++batches;
    }
    epoch_loss.push_back(static_cast<float>(loss_sum / static_cast<double>(batches)));
  }
  return epoch_loss;
}

}  // namespace

Tensor Patchify(const Tensor& images, std::int64_t patch_size) {
  RML_CHECK(images.rank() == 4 && images.shape()[1] == 1, "images must be [n, 1, s, s]");
  const std::int64_t n = images.shape()[0];
  const std::int64_t s = images.shape()[2];
  RML_CHECK(images.shape()[3] == s && s % patch_size == 0,
            "images must be square and a whole number of patches across");
  const std::int64_t across = s / patch_size;
  const Tensor source = images.Contiguous();
  Tensor patches = Tensor::Empty(Shape{n, across * across, patch_size * patch_size});
  float* out = patches.data<float>();
  for (std::int64_t i = 0; i < n; ++i) {
    const float* image = source.data<float>() + i * s * s;
    for (std::int64_t pr = 0; pr < across; ++pr) {
      for (std::int64_t pc = 0; pc < across; ++pc) {
        for (std::int64_t r = 0; r < patch_size; ++r) {
          for (std::int64_t c = 0; c < patch_size; ++c) {
            *out++ = image[(pr * patch_size + r) * s + pc * patch_size + c];
          }
        }
      }
    }
  }
  return patches;
}

VisionTransformer::VisionTransformer(const VitConfig& config, random::Generator& gen)
    : config_(config) {
  RML_CHECK(config.image_size % config.patch_size == 0, "patches must tile the image");
  const std::int64_t across = config.image_size / config.patch_size;
  num_patches_ = across * across;
  const std::int64_t d = config.embed_dim;
  patch_embedding_ =
      RegisterModule("patch_embedding",
                     std::make_shared<nn::Linear>(config.patch_size * config.patch_size, d, gen));
  class_token_ = RegisterParameter("class_token", random::Normal(Shape{1, 1, d}, gen, 0, 0.02f));
  if (config.position_embedding) {
    position_embedding_ = RegisterParameter(
        "position_embedding", random::Normal(Shape{num_patches_ + 1, d}, gen, 0, 0.02f));
  }
  for (std::int64_t i = 0; i < config.num_layers; ++i) {
    blocks_.push_back(RegisterModule(
        "block" + std::to_string(i),
        std::make_shared<nn::TransformerBlock>(d, config.num_heads, gen,
                                               nn::TransformerBlockOptions{.causal = false})));
  }
  final_norm_ = RegisterModule("final_norm", std::make_shared<nn::LayerNorm>(d));
  head_ = RegisterModule("head", std::make_shared<nn::Linear>(d, config.num_classes, gen));
}

Variable VisionTransformer::Forward(const Tensor& patches) {
  RML_CHECK(patches.rank() == 3 && patches.shape()[1] == num_patches_,
            "patches must be [n, num_patches, patch_size^2]");
  const std::int64_t n = patches.shape()[0];
  const Variable tokens = patch_embedding_->Forward(Variable(patches));
  const Variable parts[] = {autograd::Expand(class_token_, Shape{n, 1, config_.embed_dim}), tokens};
  Variable x = autograd::Concat(parts, 1);
  if (config_.position_embedding) x = autograd::Add(x, position_embedding_);
  for (const auto& block : blocks_) x = block->Forward(x);
  return head_->Forward(final_norm_->Forward(autograd::Select(x, 1, 0)));
}

VitResult TrainVit(const VitOptions& options) {
  const Glyphs train = SyntheticGlyphs(options.train_size, options.seed * 2);
  const Glyphs test = SyntheticGlyphs(options.test_size, options.seed * 2 + 1);
  const VitConfig config;
  const Tensor train_patches = Patchify(train.images, config.patch_size);
  const Tensor test_patches = Patchify(test.images, config.patch_size);

  VitResult result;
  random::Generator init(options.seed, /*stream=*/19);
  VisionTransformer model(config, init);
  result.parameters = model.NumParameters();
  result.epoch_loss = Train(model, train_patches, train.labels, options);
  result.train_accuracy = Accuracy(model, train_patches, train.labels);
  result.test_accuracy = Accuracy(model, test_patches, test.labels);
  return result;
}

}  // namespace rml::examples

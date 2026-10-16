#ifndef EXAMPLES_VIT_VIT_H_
#define EXAMPLES_VIT_VIT_H_

// A Vision Transformer on the glyph images from examples/cnn.
// https://rayaq.ca/ml-models/vision-transformer
//
// The image is cut into 3x3 patches, each flattened and projected to a token;
// a learned class token joins them, learned position embeddings are added, and
// non-causal Transformer blocks let every patch attend to every other. The
// class token's final state is read out by a linear head.
//
// Without position embeddings the encoder cannot tell where a patch came from:
// permuting the patches permutes the patch tokens and leaves the class token
// unchanged. Unlike a CNN it has no built-in notion of locality either, so it
// needs more data than the CNN in examples/cnn to reach the same accuracy.

#include <cstdint>
#include <memory>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/nn/normalization.h"
#include "rml/nn/transformer.h"
#include "rml/random/philox.h"

namespace rml::examples {

// [n, 1, s, s] images to [n, (s/p)^2, p*p] patches in row-major patch order.
Tensor Patchify(const Tensor& images, std::int64_t patch_size);

struct VitConfig {
  std::int64_t patch_size = 3;
  std::int64_t image_size = 12;
  std::int64_t embed_dim = 32;
  std::int64_t num_heads = 4;
  std::int64_t num_layers = 2;
  std::int64_t num_classes = 6;
  bool position_embedding = true;
};

class VisionTransformer : public nn::Module {
 public:
  VisionTransformer(const VitConfig& config, random::Generator& gen);

  // patches is [n, num_patches, patch_size^2]; returns [n, num_classes] logits.
  autograd::Variable Forward(const Tensor& patches);

  std::int64_t num_patches() const { return num_patches_; }

 private:
  VitConfig config_;
  std::int64_t num_patches_;
  std::shared_ptr<nn::Linear> patch_embedding_;
  autograd::Variable class_token_;
  autograd::Variable position_embedding_;
  std::vector<std::shared_ptr<nn::TransformerBlock>> blocks_;
  std::shared_ptr<nn::LayerNorm> final_norm_;
  std::shared_ptr<nn::Linear> head_;
};

struct VitOptions {
  std::int64_t train_size = 12000;
  std::int64_t test_size = 1000;
  std::int64_t epochs = 5;
  std::int64_t batch_size = 32;
  float lr = 2e-3f;
  std::uint64_t seed = 0;
};

struct VitResult {
  std::vector<float> epoch_loss;
  float train_accuracy = 0;
  float test_accuracy = 0;
  std::int64_t parameters = 0;
};

// Trains on glyphs from SyntheticGlyphs and evaluates on fresh ones.
VitResult TrainVit(const VitOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_VIT_VIT_H_

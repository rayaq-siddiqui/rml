#include "examples/vit/vit.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/variable.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

TEST(PatchifyTest, CutsPatchesInRowMajorOrder) {
  std::vector<float> pixels(2 * 6 * 6);
  for (std::size_t i = 0; i < pixels.size(); ++i) pixels[i] = static_cast<float>(i);
  const Tensor patches = Patchify(Tensor::FromValues<float>(Shape{2, 1, 6, 6}, pixels), 3);
  ASSERT_EQ(patches.shape(), (Shape{2, 4, 9}));
  // Patch 1 is the top-right block, patch 2 the bottom-left.
  EXPECT_EQ(patches.At<float>({0, 0, 0}), 0);
  EXPECT_EQ(patches.At<float>({0, 0, 4}), 7);
  EXPECT_EQ(patches.At<float>({0, 1, 0}), 3);
  EXPECT_EQ(patches.At<float>({0, 2, 0}), 18);
  EXPECT_EQ(patches.At<float>({0, 3, 8}), 35);
  EXPECT_EQ(patches.At<float>({1, 0, 0}), 36);
}

// Reverses the order of the patches in every image.
Tensor ReversePatches(const Tensor& patches) {
  const std::int64_t n = patches.shape()[0];
  const std::int64_t count = patches.shape()[1];
  const std::int64_t size = patches.shape()[2];
  Tensor reversed = Tensor::Empty(patches.shape());
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t p = 0; p < count; ++p) {
      for (std::int64_t k = 0; k < size; ++k) {
        reversed.data<float>()[(i * count + p) * size + k] =
            patches.data<float>()[(i * count + count - 1 - p) * size + k];
      }
    }
  }
  return reversed;
}

// The largest difference between the logits for patches in order and reversed.
float PermutationChange(bool position_embedding) {
  random::Generator gen(0, 0);
  VisionTransformer model({.position_embedding = position_embedding}, gen);
  const Tensor patches = random::Normal(Shape{3, model.num_patches(), 9}, gen);
  const Tensor logits = model.Forward(patches).value();
  const Tensor reversed = model.Forward(ReversePatches(patches)).value();
  EXPECT_EQ(logits.shape(), (Shape{3, 6}));
  float change = 0;
  for (std::int64_t i = 0; i < logits.numel(); ++i) {
    change = std::max(change, std::abs(logits.data<float>()[i] - reversed.data<float>()[i]));
  }
  return change;
}

TEST(VisionTransformerTest, WithoutPositionsPatchOrderIsInvisible) {
  EXPECT_LT(PermutationChange(/*position_embedding=*/false), 1e-5f);
}

TEST(VisionTransformerTest, PositionEmbeddingsMakePatchOrderMatter) {
  EXPECT_GT(PermutationChange(/*position_embedding=*/true), 1e-3f);
}

TEST(TrainVitTest, LearnsTheGlyphs) {
  const VitResult result = TrainVit({.train_size = 4000, .test_size = 500, .epochs = 4});
  ASSERT_EQ(result.epoch_loss.size(), 4u);
  EXPECT_LT(result.epoch_loss.back(), result.epoch_loss.front());
  // 77% after 4 epochs on 4000 images (chance: 17%); the default 12000
  // images and 5 epochs reach 85 to 89%, still below the CNN's 94% on 4000.
  EXPECT_GT(result.test_accuracy, 0.65f);
}

}  // namespace
}  // namespace rml::examples

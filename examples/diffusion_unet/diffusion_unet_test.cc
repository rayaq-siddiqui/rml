#include "examples/diffusion_unet/diffusion_unet.h"

#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/grad_check.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

TEST(GlyphImagesTest, EachIsOneCleanGlyph) {
  const Tensor images = MakeGlyphImages(300, 1);
  ASSERT_EQ(images.shape(), (Shape{300, 1, kUnetImageSize, kUnetImageSize}));
  std::vector<std::int64_t> counts(kUnetGlyphs);
  for (std::int64_t i = 0; i < 300; ++i) {
    for (std::int64_t p = 0; p < kUnetImageSize * kUnetImageSize; ++p) {
      const float v = images.data<float>()[i * kUnetImageSize * kUnetImageSize + p];
      EXPECT_TRUE(v == 1.0f || v == -1.0f);
    }
    std::int64_t glyph = -1;
    ASSERT_TRUE(IsCleanGlyph(images, i, &glyph));
    ++counts[static_cast<std::size_t>(glyph)];
  }
  for (const std::int64_t count : counts) EXPECT_GT(count, 25);
}

TEST(GlyphImagesTest, StrayPixelIsNotClean) {
  Tensor images = MakeGlyphImages(1, 2);
  float* image = images.data<float>();
  for (std::int64_t p = 0; p < kUnetImageSize * kUnetImageSize; ++p) {
    if (image[p] < 0) {
      image[p] = 0.3f;
      break;
    }
  }
  EXPECT_FALSE(IsCleanGlyph(images, 0));
  EXPECT_FALSE(IsCleanGlyph(Tensor::Full(images.shape(), -1.0f), 0));
}

TEST(Upsample2xTest, CopiesBlocksAndSumsGradients) {
  const Tensor x = Tensor::FromValues<float>(Shape{1, 1, 2, 2}, std::vector<float>{1, 2, 3, 4});
  const Tensor y = Upsample2x(Variable(x)).value();
  ASSERT_EQ(y.shape(), (Shape{1, 1, 4, 4}));
  const std::vector<float> expected = {1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4};
  for (std::int64_t i = 0; i < 16; ++i) EXPECT_EQ(y.data<float>()[i], expected[i]);

  random::Generator gen(3, /*stream=*/0);
  const Tensor weights = random::Normal(Shape{2, 3, 4, 6}, gen);
  const auto fn = [&](std::span<const Variable> inputs) {
    return autograd::SumAll(Upsample2x(inputs[0]) * Variable(weights));
  };
  const std::vector<Tensor> inputs = {random::Normal(Shape{2, 3, 2, 3}, gen)};
  const Status status = autograd::GradCheck(fn, inputs);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(ResidualBlockTest, GradientsMatchFiniteDifferences) {
  random::Generator gen(4, /*stream=*/0);
  ResidualBlock block(2, 3, 4, gen);
  const auto fn = [&](std::span<const Variable> inputs) {
    return autograd::SumAll(autograd::Square(block.Forward(inputs[0], inputs[1])));
  };
  const std::vector<Tensor> inputs = {random::Normal(Shape{2, 2, 4, 4}, gen),
                                      random::Normal(Shape{2, 4}, gen)};
  const Status status = autograd::GradCheck(fn, inputs);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(UnetTest, PredictsNoiseOfTheImageShapeAndSkipsChangeOnlyTheGraph) {
  random::Generator gen_a(5, /*stream=*/0);
  random::Generator gen_b(5, /*stream=*/0);
  Unet with_skips({.channels = 4, .time_dim = 8}, gen_a);
  Unet without_skips({.channels = 4, .time_dim = 8, .skips = false}, gen_b);
  EXPECT_EQ(with_skips.NumParameters(), without_skips.NumParameters());

  random::Generator gen(6, /*stream=*/0);
  const Tensor x = random::Normal(Shape{3, 1, kUnetImageSize, kUnetImageSize}, gen);
  const Tensor timesteps =
      Tensor::FromValues<std::int32_t>(Shape{3}, std::vector<std::int32_t>{0, 7, 99});
  const Tensor a = with_skips.Forward(x, timesteps).value();
  const Tensor b = without_skips.Forward(x, timesteps).value();
  ASSERT_EQ(a.shape(), x.shape());
  double difference = 0;
  for (std::int64_t i = 0; i < a.numel(); ++i) {
    difference += std::abs(a.data<float>()[i] - b.data<float>()[i]);
  }
  EXPECT_GT(difference, 0);
}

TEST(CompareSkipsTest, SkipsDenoiseBetterAtLowNoise) {
  // A run too short to sample clean glyphs; the full one is in the header.
  DiffusionUnetOptions options;
  options.unet.channels = 8;
  options.train_size = 1024;
  options.epochs = 12;
  options.lr = 3e-3f;
  options.eval_size = 256;
  options.num_samples = 8;
  const DiffusionUnetResult result = CompareSkips(options);
  EXPECT_LT(result.unet.low_noise_mse, result.no_skips.low_noise_mse);
  EXPECT_LT(result.unet.epoch_loss.back(), result.unet.epoch_loss.front());
}

}  // namespace
}  // namespace rml::examples

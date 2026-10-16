#include "examples/vae/vae.h"

#include <cstddef>
#include <cstdint>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::examples {
namespace {

TEST(BarsImagesTest, EveryImageIsOneRowAndOneColumn) {
  const Tensor images = MakeBarsImages(300, 4);
  ASSERT_EQ(images.shape(), (Shape{300, kBarsPixels}));
  for (std::int64_t i = 0; i < 300; ++i) {
    EXPECT_TRUE(IsBarsImage(images.data<float>() + i * kBarsPixels)) << i;
  }
  EXPECT_TRUE(AllClose(MakeBarsImages(20, 4), images.Slice(0, 0, 20), 0.0f));
}

TEST(BarsImagesTest, RejectsOtherImages) {
  Tensor image = MakeBarsImages(1, 5);
  float* pixels = image.data<float>();
  EXPECT_TRUE(IsBarsImage(pixels));
  // An extra lit pixel off both bars.
  for (std::int64_t i = 0; i < kBarsPixels; ++i) {
    if (pixels[i] == 0) {
      pixels[i] = 1;
      break;
    }
  }
  EXPECT_FALSE(IsBarsImage(pixels));

  Tensor blank = Tensor::Zeros(Shape{kBarsPixels});
  EXPECT_FALSE(IsBarsImage(blank.data<float>()));
  // Two rows and no column.
  for (std::int64_t k = 0; k < kBarsSide; ++k) {
    blank.data<float>()[k] = 1;
    blank.data<float>()[kBarsSide + k] = 1;
  }
  EXPECT_FALSE(IsBarsImage(blank.data<float>()));
}

TEST(TrainVaeTest, ReconstructsAndGeneratesBarsImages) {
  const VaeResult result = TrainVae({});
  ASSERT_FALSE(result.epoch_loss.empty());
  // Across seeds the negative ELBO falls from about 35 nats to 6 to 9, of
  // which about 6 is the KL that the latent code costs.
  EXPECT_LT(result.epoch_loss.back(), 0.3f * result.epoch_loss.front());
  EXPECT_GT(result.epoch_kl.back(), 2.0f);
  EXPECT_GE(result.reconstruction_accuracy, 0.99f);
  // Random pixels are essentially never a valid image; prior samples are
  // valid 20 to 50% of the time, failing only near the boundaries between
  // the 64 regions of the latent plane, and reach most of the images.
  EXPECT_GE(result.valid_sample_fraction, 0.1f);
  EXPECT_GE(result.distinct_samples, 32);
  EXPECT_EQ(result.latent_grid.size(), static_cast<std::size_t>(25 * kBarsPixels));
}

}  // namespace
}  // namespace rml::examples

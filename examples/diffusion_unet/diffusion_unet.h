#ifndef EXAMPLES_DIFFUSION_UNET_DIFFUSION_UNET_H_
#define EXAMPLES_DIFFUSION_UNET_DIFFUSION_UNET_H_

// A diffusion model on images with a time-conditioned U-Net as its noise
// predictor.
// https://rayaq.ca/ml-models/diffusion-unet
//
// The images are 12 x 12 in {-1, 1}: one of six 4 x 4 glyphs at a random
// position. The forward and reverse chains are those of examples/diffusion;
// only eps(x_t, t) changes. A U-Net encodes the image down to 3 x 3 with
// strided convolutions and decodes it back up with nearest-neighbour
// upsampling, and every decoder level is joined (concatenated) with the
// encoder activations at its resolution. Each residual block adds a learned
// projection of the timestep embedding to its channels, so the same weights
// denoise at every noise level. The skips carry the fine detail that the
// 3 x 3 bottleneck cannot, which matters most at low noise, when the noise to
// predict is small and has to be separated pixel by pixel from the image.
// The comparison is the same network with zeros in place of its skips (same
// parameters, so only the information path differs).
//
// After 40 epochs on 4096 images (seed 0, 110k parameters each) the U-Net
// predicts held-out noise with an MSE of 0.018 for t < 25 against 0.088
// without skips, and 0.020 against 0.033 for the noisier rest: the skips
// matter most where the detail is. Of 100 samples, 38% are exactly a glyph,
// covering five of the six, against none for the skip-less twin, whose
// samples are mostly background with a few stray pixels.

#include <cstdint>
#include <memory>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"
#include "rml/nn/conv.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/random/philox.h"

namespace rml::examples {

inline constexpr std::int64_t kUnetImageSize = 12;
inline constexpr std::int64_t kUnetGlyphs = 6;
inline constexpr std::int64_t kUnetGlyphSize = 4;

// f32 [n, 1, 12, 12]: -1 background and +1 glyph pixels.
Tensor MakeGlyphImages(std::int64_t n, std::uint64_t seed);

// Whether image `index` of [n, 1, 12, 12] `images`, thresholded at 0, is
// exactly one glyph at one position; if so and `glyph` is not null, which.
bool IsCleanGlyph(const Tensor& images, std::int64_t index, std::int64_t* glyph = nullptr);

// [n, c, h, w] -> [n, c, 2h, 2w], each pixel copied into a 2 x 2 block; the
// gradient sums each block.
autograd::Variable Upsample2x(const autograd::Variable& x);

// conv(silu(conv(silu(x)) + proj(t))) + skip(x), with skip a 1 x 1
// convolution when the channel counts differ.
class ResidualBlock : public nn::Module {
 public:
  ResidualBlock(std::int64_t in_channels, std::int64_t out_channels, std::int64_t time_dim,
                random::Generator& gen);

  // x [n, in, h, w], time [n, time_dim] -> [n, out, h, w].
  autograd::Variable Forward(const autograd::Variable& x, const autograd::Variable& time);

 private:
  std::shared_ptr<nn::Conv2d> conv1_;
  std::shared_ptr<nn::Linear> time_proj_;
  std::shared_ptr<nn::Conv2d> conv2_;
  std::shared_ptr<nn::Conv2d> skip_;
};

struct UnetConfig {
  std::int64_t channels = 16;  // At 12 x 12; doubled at 6 x 6 and 3 x 3.
  std::int64_t time_dim = 32;
  bool skips = true;  // false feeds zeros where the encoder activations go.
};

// 12 x 12 -> 6 x 6 -> 3 x 3 and back, predicting the noise in x_t.
class Unet : public nn::Module {
 public:
  Unet(const UnetConfig& config, random::Generator& gen);

  // x [n, 1, 12, 12], i32 timesteps [n] -> eps [n, 1, 12, 12].
  autograd::Variable Forward(const Tensor& x, const Tensor& timesteps);

 private:
  UnetConfig config_;
  std::shared_ptr<nn::Linear> time_in_;
  std::shared_ptr<nn::Linear> time_out_;
  std::shared_ptr<nn::Conv2d> in_;
  std::shared_ptr<ResidualBlock> enc1_;
  std::shared_ptr<nn::Conv2d> down1_;
  std::shared_ptr<ResidualBlock> enc2_;
  std::shared_ptr<nn::Conv2d> down2_;
  std::shared_ptr<ResidualBlock> mid_;
  std::shared_ptr<ResidualBlock> dec2_;
  std::shared_ptr<ResidualBlock> dec1_;
  std::shared_ptr<nn::Conv2d> out_;
};

struct DiffusionUnetOptions {
  std::int64_t steps = 100;
  float beta_start = 1e-4f;
  float beta_end = 0.1f;
  UnetConfig unet;
  std::int64_t train_size = 4096;
  std::int64_t epochs = 40;
  std::int64_t batch_size = 64;
  float lr = 3e-3f;  // Peak of a warmup-cosine schedule.
  std::int64_t eval_size = 1000;
  std::int64_t num_samples = 100;
  std::uint64_t seed = 0;
};

struct DiffusionUnetModelResult {
  std::int64_t parameters = 0;
  std::vector<float> epoch_loss;
  // Held-out noise-prediction MSE for t < steps / 4 and for the rest.
  float low_noise_mse = 0;
  float high_noise_mse = 0;
  // Of the samples: the fraction that is exactly a glyph, and how many of
  // the six glyphs appear among those.
  float clean_fraction = 0;
  std::int64_t glyphs_seen = 0;
  Tensor samples;  // [num_samples, 1, 12, 12]
};

struct DiffusionUnetResult {
  DiffusionUnetModelResult unet;
  DiffusionUnetModelResult no_skips;
};

// Trains the U-Net and its skip-less twin on the same data and noise.
DiffusionUnetResult CompareSkips(const DiffusionUnetOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_DIFFUSION_UNET_DIFFUSION_UNET_H_

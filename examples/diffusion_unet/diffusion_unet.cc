#include "examples/diffusion_unet/diffusion_unet.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "examples/diffusion/diffusion.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/regression.h"
#include "rml/nn/conv.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/optim/schedule.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

constexpr std::int64_t kPixels = kUnetImageSize * kUnetImageSize;
constexpr std::int64_t kPositions = kUnetImageSize - kUnetGlyphSize + 1;
// Large batches of im2col columns get big, so inference runs in chunks.
constexpr std::int64_t kInferenceChunk = 250;

constexpr const char* kGlyphRows[kUnetGlyphs][kUnetGlyphSize] = {
    {"....", "####", "....", "...."},  // horizontal bar
    {".#..", ".#..", ".#..", ".#.."},  // vertical bar
    {"#...", ".#..", "..#.", "...#"},  // diagonal
    {"...#", "..#.", ".#..", "#..."},  // anti-diagonal
    {".#..", "###.", ".#..", "...."},  // cross
    {"###.", "#.#.", "###.", "...."},  // ring
};

bool GlyphPixel(std::int64_t glyph, std::int64_t top, std::int64_t left, std::int64_t row,
                std::int64_t col) {
  const std::int64_t r = row - top;
  const std::int64_t c = col - left;
  if (r < 0 || r >= kUnetGlyphSize || c < 0 || c >= kUnetGlyphSize) return false;
  return kGlyphRows[glyph][r][c] == '#';
}

std::shared_ptr<nn::Conv2d> Conv3x3(std::int64_t in, std::int64_t out, random::Generator& gen,
                                    std::int64_t stride = 1) {
  return std::make_shared<nn::Conv2d>(in, out, 3, gen,
                                      nn::Conv2dOptions{.stride = stride, .padding = 1});
}

Tensor RandomTimesteps(std::int64_t n, std::int64_t steps, random::Generator& gen) {
  Tensor timesteps = Tensor::Empty(Shape{n}, DType::kI32);
  for (std::int64_t i = 0; i < n; ++i) {
    timesteps.data<std::int32_t>()[i] =
        static_cast<std::int32_t>(gen.UniformInt(static_cast<std::uint64_t>(steps)));
  }
  return timesteps;
}

Tensor PredictNoise(Unet& model, const Tensor& x, const Tensor& timesteps) {
  autograd::NoGradGuard no_grad;
  const std::int64_t n = x.shape()[0];
  std::vector<Tensor> parts;
  for (std::int64_t start = 0; start < n; start += kInferenceChunk) {
    const std::int64_t end = std::min(n, start + kInferenceChunk);
    parts.push_back(model
                        .Forward(x.Slice(0, start, end).Contiguous(),
                                 timesteps.Slice(0, start, end).Contiguous())
                        .value());
  }
  return Concat(parts, 0);
}

Tensor Sample(Unet& model, const NoiseSchedule& schedule, std::int64_t n, random::Generator& gen) {
  const Shape shape{n, 1, kUnetImageSize, kUnetImageSize};
  Tensor x = random::Normal(shape, gen);
  Tensor timesteps = Tensor::Empty(Shape{n}, DType::kI32);
  for (std::int64_t t = schedule.steps() - 1; t >= 0; --t) {
    for (std::int64_t i = 0; i < n; ++i) {
      timesteps.data<std::int32_t>()[i] = static_cast<std::int32_t>(t);
    }
    const Tensor eps = PredictNoise(model, x, timesteps);
    const auto ut = static_cast<std::size_t>(t);
    const float beta = schedule.betas[ut];
    const float alpha_bar = schedule.alpha_bars[ut];
    const float alpha_bar_prev = t > 0 ? schedule.alpha_bars[ut - 1] : 1.0f;
    // The images lie in [-1, 1], so the implied x_0 is clipped there before
    // taking the mean of q(x_{t-1} | x_t, x_0); this keeps early, poor x_0
    // estimates from pushing pixels past the data range.
    const float x0_scale = 1 / std::sqrt(alpha_bar);
    const float x0_eps_scale = std::sqrt(1 - alpha_bar);
    const float x0_coef = std::sqrt(alpha_bar_prev) * beta / (1 - alpha_bar);
    const float xt_coef = std::sqrt(1 - beta) * (1 - alpha_bar_prev) / (1 - alpha_bar);
    const float noise_scale = std::sqrt(beta * (1 - alpha_bar_prev) / (1 - alpha_bar));
    const Tensor z = random::Normal(shape, gen);
    float* xs = x.data<float>();
    for (std::int64_t i = 0; i < x.numel(); ++i) {
      const float x0 =
          std::clamp((xs[i] - x0_eps_scale * eps.data<float>()[i]) * x0_scale, -1.0f, 1.0f);
      xs[i] = x0_coef * x0 + xt_coef * xs[i] + noise_scale * z.data<float>()[i];
    }
  }
  return x;
}

Tensor Flat(const Tensor& images) { return images.Reshape({images.shape()[0], kPixels}); }

DiffusionUnetModelResult TrainAndEvaluate(const UnetConfig& config, const Tensor& train,
                                          const Tensor& eval, const NoiseSchedule& schedule,
                                          const DiffusionUnetOptions& options) {
  random::Generator init(options.seed, /*stream=*/34);
  Unet model(config, init);
  random::Generator gen(options.seed, /*stream=*/35);
  optim::AdamW optimizer(model.Parameters(), {.lr = options.lr});
  data::TensorDataset dataset({train});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});

  DiffusionUnetModelResult result;
  result.parameters = model.NumParameters();
  const std::int64_t total_steps = options.epochs * loader.num_batches();
  std::int64_t step = 0;
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    loader.StartEpoch(epoch);
    double loss_sum = 0;
    std::int64_t batches = 0;
    while (loader.Next(batch)) {
      const std::int64_t n = batch[0].shape()[0];
      const Tensor timesteps = RandomTimesteps(n, options.steps, gen);
      const Tensor eps = random::Normal(batch[0].shape(), gen);
      const Tensor xt =
          AddNoise(schedule, Flat(batch[0]), Flat(eps), timesteps).Reshape(batch[0].shape());
      optimizer.set_lr(optim::WarmupCosine(step++, options.lr, total_steps / 50, total_steps));
      optimizer.ZeroGrad();
      const Variable loss = losses::MseLoss(model.Forward(xt, timesteps), eps);
      loss.Backward();
      optimizer.Step();
      loss_sum += loss.Item();
      ++batches;
    }
    result.epoch_loss.push_back(static_cast<float>(loss_sum / static_cast<double>(batches)));
  }

  random::Generator eval_gen(options.seed, /*stream=*/36);
  const std::int64_t n = eval.shape()[0];
  const Tensor timesteps = RandomTimesteps(n, options.steps, eval_gen);
  const Tensor eps = random::Normal(eval.shape(), eval_gen);
  const Tensor xt = AddNoise(schedule, Flat(eval), Flat(eps), timesteps).Reshape(eval.shape());
  const Tensor predicted = PredictNoise(model, xt, timesteps);
  double sums[2] = {0, 0};
  std::int64_t counts[2] = {0, 0};
  for (std::int64_t i = 0; i < n; ++i) {
    const int band = timesteps.data<std::int32_t>()[i] < options.steps / 4 ? 0 : 1;
    for (std::int64_t p = i * kPixels; p < (i + 1) * kPixels; ++p) {
      const double error = predicted.data<float>()[p] - eps.data<float>()[p];
      sums[band] += error * error;
    }
    counts[band] += kPixels;
  }
  result.low_noise_mse = static_cast<float>(sums[0] / static_cast<double>(counts[0]));
  result.high_noise_mse = static_cast<float>(sums[1] / static_cast<double>(counts[1]));

  random::Generator sample_gen(options.seed, /*stream=*/37);
  result.samples = Sample(model, schedule, options.num_samples, sample_gen);
  std::vector<bool> seen(kUnetGlyphs);
  std::int64_t clean = 0;
  for (std::int64_t i = 0; i < options.num_samples; ++i) {
    std::int64_t glyph = 0;
    if (!IsCleanGlyph(result.samples, i, &glyph)) continue;
    ++clean;
    seen[static_cast<std::size_t>(glyph)] = true;
  }
  result.clean_fraction = static_cast<float>(clean) / static_cast<float>(options.num_samples);
  result.glyphs_seen = std::count(seen.begin(), seen.end(), true);
  return result;
}

}  // namespace

Tensor MakeGlyphImages(std::int64_t n, std::uint64_t seed) {
  RML_CHECK(n > 0, "n must be positive");
  random::Generator gen(seed, /*stream=*/33);
  Tensor images = Tensor::Full(Shape{n, 1, kUnetImageSize, kUnetImageSize}, -1.0f);
  for (std::int64_t i = 0; i < n; ++i) {
    const auto glyph = static_cast<std::int64_t>(gen.UniformInt(kUnetGlyphs));
    const auto top = static_cast<std::int64_t>(gen.UniformInt(kPositions));
    const auto left = static_cast<std::int64_t>(gen.UniformInt(kPositions));
    float* image = images.data<float>() + i * kPixels;
    for (std::int64_t r = 0; r < kUnetImageSize; ++r) {
      for (std::int64_t c = 0; c < kUnetImageSize; ++c) {
        if (GlyphPixel(glyph, top, left, r, c)) image[r * kUnetImageSize + c] = 1.0f;
      }
    }
  }
  return images;
}

bool IsCleanGlyph(const Tensor& images, std::int64_t index, std::int64_t* glyph) {
  const float* image = images.data<float>() + index * kPixels;
  for (std::int64_t g = 0; g < kUnetGlyphs; ++g) {
    for (std::int64_t top = 0; top < kPositions; ++top) {
      for (std::int64_t left = 0; left < kPositions; ++left) {
        bool match = true;
        for (std::int64_t p = 0; p < kPixels && match; ++p) {
          match =
              (image[p] > 0) == GlyphPixel(g, top, left, p / kUnetImageSize, p % kUnetImageSize);
        }
        if (!match) continue;
        if (glyph != nullptr) *glyph = g;
        return true;
      }
    }
  }
  return false;
}

Variable Upsample2x(const Variable& x) {
  RML_CHECK(x.value().rank() == 4, "Upsample2x takes [n, c, h, w]");
  const Shape& shape = x.value().shape();
  const std::int64_t n = shape[0], c = shape[1], h = shape[2], w = shape[3];
  const Variable blocks = autograd::Reshape(x, Shape{n, c, h, 1, w, 1}) *
                          Variable(Tensor::Full(Shape{1, 1, 1, 2, 1, 2}, 1.0f));
  return autograd::Reshape(blocks, Shape{n, c, 2 * h, 2 * w});
}

ResidualBlock::ResidualBlock(std::int64_t in_channels, std::int64_t out_channels,
                             std::int64_t time_dim, random::Generator& gen)
    : conv1_(RegisterModule("conv1", Conv3x3(in_channels, out_channels, gen))),
      time_proj_(
          RegisterModule("time_proj", std::make_shared<nn::Linear>(time_dim, out_channels, gen))),
      conv2_(RegisterModule("conv2", Conv3x3(out_channels, out_channels, gen))) {
  if (in_channels != out_channels) {
    skip_ = RegisterModule("skip", std::make_shared<nn::Conv2d>(in_channels, out_channels, 1, gen));
  }
}

Variable ResidualBlock::Forward(const Variable& x, const Variable& time) {
  Variable h = conv1_->Forward(autograd::Silu(x));
  const Variable shift = time_proj_->Forward(autograd::Silu(time));
  const Shape& shape = shift.value().shape();
  h = h + autograd::Reshape(shift, Shape{shape[0], shape[1], 1, 1});
  h = conv2_->Forward(autograd::Silu(h));
  return h + (skip_ ? skip_->Forward(x) : x);
}

Unet::Unet(const UnetConfig& config, random::Generator& gen)
    : config_(config),
      time_in_(RegisterModule(
          "time_in", std::make_shared<nn::Linear>(config.time_dim, 2 * config.time_dim, gen))),
      time_out_(RegisterModule("time_out", std::make_shared<nn::Linear>(
                                               2 * config.time_dim, 2 * config.time_dim, gen))) {
  const std::int64_t c = config.channels;
  const std::int64_t t = 2 * config.time_dim;
  in_ = RegisterModule("in", Conv3x3(1, c, gen));
  enc1_ = RegisterModule("enc1", std::make_shared<ResidualBlock>(c, c, t, gen));
  down1_ = RegisterModule("down1", Conv3x3(c, 2 * c, gen, /*stride=*/2));
  enc2_ = RegisterModule("enc2", std::make_shared<ResidualBlock>(2 * c, 2 * c, t, gen));
  down2_ = RegisterModule("down2", Conv3x3(2 * c, 2 * c, gen, /*stride=*/2));
  mid_ = RegisterModule("mid", std::make_shared<ResidualBlock>(2 * c, 2 * c, t, gen));
  dec2_ = RegisterModule("dec2", std::make_shared<ResidualBlock>(4 * c, 2 * c, t, gen));
  dec1_ = RegisterModule("dec1", std::make_shared<ResidualBlock>(3 * c, c, t, gen));
  out_ = RegisterModule("out", Conv3x3(c, 1, gen));
}

Variable Unet::Forward(const Tensor& x, const Tensor& timesteps) {
  RML_CHECK(x.rank() == 4 && x.shape()[1] == 1 && x.shape()[2] == kUnetImageSize &&
                x.shape()[3] == kUnetImageSize,
            "x must be [n, 1, 12, 12]");
  const Variable time = time_out_->Forward(
      autograd::Silu(time_in_->Forward(Variable(TimestepEmbedding(timesteps, config_.time_dim)))));
  const auto skip = [&](const Variable& encoded) {
    return config_.skips ? encoded : Variable(Tensor::Zeros(encoded.value().shape()));
  };

  const Variable s1 = enc1_->Forward(in_->Forward(Variable(x)), time);  // 12 x 12
  const Variable s2 = enc2_->Forward(down1_->Forward(s1), time);        // 6 x 6
  Variable h = mid_->Forward(down2_->Forward(s2), time);                // 3 x 3
  const Variable up2[] = {Upsample2x(h), skip(s2)};
  h = dec2_->Forward(autograd::Concat(up2, 1), time);
  const Variable up1[] = {Upsample2x(h), skip(s1)};
  h = dec1_->Forward(autograd::Concat(up1, 1), time);
  return out_->Forward(autograd::Silu(h));
}

DiffusionUnetResult CompareSkips(const DiffusionUnetOptions& options) {
  const NoiseSchedule schedule =
      LinearNoiseSchedule(options.steps, options.beta_start, options.beta_end);
  const Tensor train = MakeGlyphImages(options.train_size, options.seed * 2);
  const Tensor eval = MakeGlyphImages(options.eval_size, options.seed * 2 + 1);
  UnetConfig no_skips = options.unet;
  no_skips.skips = false;
  return {.unet = TrainAndEvaluate(options.unet, train, eval, schedule, options),
          .no_skips = TrainAndEvaluate(no_skips, train, eval, schedule, options)};
}

}  // namespace rml::examples

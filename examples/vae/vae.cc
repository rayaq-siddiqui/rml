#include "examples/vae/vae.h"

#include <cstdint>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/classification.h"
#include "rml/losses/reduction.h"
#include "rml/losses/variational.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

struct Posterior {
  Variable mean;
  Variable log_var;
};

class Vae : public nn::Module {
 public:
  Vae(std::int64_t hidden_size, std::int64_t latent_size, random::Generator& gen)
      : encoder_(Register("encoder", kBarsPixels, hidden_size, gen)),
        mean_(Register("mean", hidden_size, latent_size, gen)),
        log_var_(Register("log_var", hidden_size, latent_size, gen)),
        decoder_hidden_(Register("decoder_hidden", latent_size, hidden_size, gen)),
        decoder_out_(Register("decoder_out", hidden_size, kBarsPixels, gen)) {}

  Posterior Encode(const Variable& x) {
    const Variable h = autograd::Relu(encoder_->Forward(x));
    return {mean_->Forward(h), log_var_->Forward(h)};
  }

  // Bernoulli logits for each pixel.
  Variable Decode(const Variable& z) {
    return decoder_out_->Forward(autograd::Relu(decoder_hidden_->Forward(z)));
  }

 private:
  std::shared_ptr<nn::Linear> Register(std::string name, std::int64_t in, std::int64_t out,
                                       random::Generator& gen) {
    return RegisterModule(std::move(name), std::make_shared<nn::Linear>(in, out, gen));
  }

  std::shared_ptr<nn::Linear> encoder_;
  std::shared_ptr<nn::Linear> mean_;
  std::shared_ptr<nn::Linear> log_var_;
  std::shared_ptr<nn::Linear> decoder_hidden_;
  std::shared_ptr<nn::Linear> decoder_out_;
};

// Pixels of the logits' sigmoid above 0.5, as {0, 1}.
Tensor Threshold(const Tensor& logits) {
  Tensor out = Tensor::Empty(logits.shape());
  for (std::int64_t i = 0; i < logits.numel(); ++i) {
    out.data<float>()[i] = logits.data<float>()[i] > 0 ? 1.0f : 0.0f;
  }
  return out;
}

// The lit row and column of a valid bars image, as one index in [0, 64).
std::int64_t BarsMode(const float* pixels) {
  for (std::int64_t r = 0; r < kBarsSide; ++r) {
    bool full = true;
    for (std::int64_t c = 0; c < kBarsSide; ++c) full = full && pixels[r * kBarsSide + c] == 1;
    if (!full) continue;
    for (std::int64_t c = 0; c < kBarsSide; ++c) {
      bool column = true;
      for (std::int64_t rr = 0; rr < kBarsSide; ++rr) {
        column = column && pixels[rr * kBarsSide + c] == 1;
      }
      if (column) return r * kBarsSide + c;
    }
  }
  return -1;
}

}  // namespace

Tensor MakeBarsImages(std::int64_t n, std::uint64_t seed) {
  random::Generator gen(seed, /*stream=*/7);
  Tensor images = Tensor::Zeros(Shape{n, kBarsPixels});
  for (std::int64_t i = 0; i < n; ++i) {
    float* pixels = images.data<float>() + i * kBarsPixels;
    const auto row = static_cast<std::int64_t>(gen.UniformInt(kBarsSide));
    const auto column = static_cast<std::int64_t>(gen.UniformInt(kBarsSide));
    for (std::int64_t k = 0; k < kBarsSide; ++k) {
      pixels[row * kBarsSide + k] = 1;
      pixels[k * kBarsSide + column] = 1;
    }
  }
  return images;
}

bool IsBarsImage(const float* pixels) {
  std::int64_t lit = 0;
  for (std::int64_t i = 0; i < kBarsPixels; ++i) lit += pixels[i] == 1 ? 1 : 0;
  return lit == 2 * kBarsSide - 1 && BarsMode(pixels) >= 0;
}

VaeResult TrainVae(const VaeOptions& options) {
  random::Generator init(options.seed, /*stream=*/8);
  Vae vae(options.hidden_size, options.latent_size, init);
  random::Generator noise(options.seed, /*stream=*/9);

  const std::vector<Variable> params = vae.Parameters();
  optim::AdamW optimizer(params, {.lr = options.lr});
  data::TensorDataset dataset({MakeBarsImages(options.train_size, options.seed * 2)});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});

  VaeResult result;
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    loader.StartEpoch(epoch);
    double loss_sum = 0;
    double kl_sum = 0;
    std::int64_t images = 0;
    while (loader.Next(batch)) {
      const std::int64_t n = batch[0].shape()[0];
      const auto per_image = 1.0f / static_cast<float>(n);
      optimizer.ZeroGrad();
      const Posterior q = vae.Encode(Variable(batch[0]));
      const Variable z = losses::ReparameterizedSample(q.mean, q.log_var, noise);
      const Variable reconstruction =
          losses::BinaryCrossEntropyWithLogits(vae.Decode(z), batch[0], losses::Reduction::kSum);
      const Variable kl =
          losses::GaussianKlToStandardNormal(q.mean, q.log_var, losses::Reduction::kSum);
      const Variable loss = (reconstruction + kl) * per_image;
      loss.Backward();
      optimizer.Step();
      loss_sum += loss.Item() * static_cast<double>(n);
      kl_sum += kl.Item();
      images += n;
    }
    result.epoch_loss.push_back(static_cast<float>(loss_sum / static_cast<double>(images)));
    result.epoch_kl.push_back(static_cast<float>(kl_sum / static_cast<double>(images)));
  }

  autograd::NoGradGuard no_grad;
  const Tensor test = MakeBarsImages(1000, options.seed * 2 + 1);
  const Tensor reconstructed = Threshold(vae.Decode(vae.Encode(Variable(test)).mean).value());
  std::int64_t correct = 0;
  for (std::int64_t i = 0; i < test.numel(); ++i) {
    correct += reconstructed.data<float>()[i] == test.data<float>()[i] ? 1 : 0;
  }
  result.reconstruction_accuracy = static_cast<float>(correct) / static_cast<float>(test.numel());

  random::Generator prior(options.seed, /*stream=*/10);
  const Tensor samples = Threshold(
      vae.Decode(Variable(random::Normal(Shape{options.num_samples, options.latent_size}, prior)))
          .value());
  std::int64_t valid = 0;
  std::set<std::int64_t> modes;
  for (std::int64_t i = 0; i < options.num_samples; ++i) {
    const float* pixels = samples.data<float>() + i * kBarsPixels;
    if (!IsBarsImage(pixels)) continue;
    ++valid;
    modes.insert(BarsMode(pixels));
  }
  result.valid_sample_fraction =
      static_cast<float>(valid) / static_cast<float>(options.num_samples);
  result.distinct_samples = static_cast<std::int64_t>(modes.size());

  if (options.latent_size == 2) {
    constexpr std::int64_t kGrid = 5;
    Tensor grid = Tensor::Empty(Shape{kGrid * kGrid, 2});
    for (std::int64_t i = 0; i < kGrid; ++i) {
      for (std::int64_t j = 0; j < kGrid; ++j) {
        grid.data<float>()[2 * (i * kGrid + j)] = -2.0f + static_cast<float>(i);
        grid.data<float>()[2 * (i * kGrid + j) + 1] = -2.0f + static_cast<float>(j);
      }
    }
    const Tensor decoded = Threshold(vae.Decode(Variable(grid)).value());
    result.latent_grid.assign(decoded.data<float>(), decoded.data<float>() + decoded.numel());
  }
  return result;
}

}  // namespace rml::examples

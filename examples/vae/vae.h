#ifndef EXAMPLES_VAE_VAE_H_
#define EXAMPLES_VAE_VAE_H_

// A variational autoencoder with a two-dimensional latent, trained on 8x8
// "bars" images: one full row and one full column lit, 64 images in all.
// https://rayaq.ca/ml-models/variational-autoencoders
//
// The encoder maps an image to q(z | x) = N(mean, exp(log_var)); a
// reparameterized sample z goes through the decoder to 64 Bernoulli logits.
// The loss is the negative ELBO per image: the summed binary cross-entropy of
// the reconstruction plus KL(q(z | x) || N(0, I)). Because the KL pulls every
// posterior toward the prior, decoding z ~ N(0, I) gives new valid images.

#include <cstdint>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::examples {

inline constexpr std::int64_t kBarsSide = 8;
inline constexpr std::int64_t kBarsPixels = kBarsSide * kBarsSide;

// [n, 64] images in {0, 1}, each with a uniformly drawn row and column lit.
Tensor MakeBarsImages(std::int64_t n, std::uint64_t seed);

// True when the 64 pixels in {0, 1} light exactly one full row and one full
// column and nothing else.
bool IsBarsImage(const float* pixels);

struct VaeOptions {
  std::int64_t latent_size = 2;
  std::int64_t hidden_size = 128;
  std::int64_t train_size = 4096;
  std::int64_t epochs = 150;
  std::int64_t batch_size = 64;
  float lr = 3e-3f;
  std::int64_t num_samples = 1000;  // Prior samples drawn after training.
  std::uint64_t seed = 0;
};

struct VaeResult {
  std::vector<float> epoch_loss;  // Negative ELBO per image, nats.
  std::vector<float> epoch_kl;    // Its KL part.
  // Fraction of pixels a fresh test set's reconstructions get right, with the
  // posterior mean as z and a 0.5 threshold.
  float reconstruction_accuracy = 0;
  // Of `num_samples` decodes of z ~ N(0, I), thresholded at 0.5: the fraction
  // that are valid bars images, and how many of the 64 images they reach.
  float valid_sample_fraction = 0;
  std::int64_t distinct_samples = 0;
  // Thresholded decodes of a 5x5 grid of latent points spanning [-2, 2]^2,
  // row-major, 64 pixels each.
  std::vector<float> latent_grid;
};

VaeResult TrainVae(const VaeOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_VAE_VAE_H_

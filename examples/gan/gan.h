#ifndef EXAMPLES_GAN_GAN_H_
#define EXAMPLES_GAN_GAN_H_

// A generative adversarial network (Goodfellow et al. 2014) on the diffusion
// example's eight Gaussians on a ring.
// https://rayaq.ca/ml-models/gans
//
// A generator G maps noise z ~ N(0, I) to points, and a discriminator D maps
// a point to a logit for "real". They play a two-player game: D minimises
// the cross-entropy of telling data from G(z), and G uses the
// non-saturating loss -log sigmoid(D(G(z))), which still gives G a strong
// gradient early on when D rejects its samples with confidence. Each step
// updates D on a real and a fake batch, then G through a frozen D.

#include <cstdint>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"

namespace rml::examples {

// The discriminator's loss: the mean binary cross-entropy of labelling
// `real_logits` 1 and `fake_logits` 0, -log s(r) - log(1 - s(f)) on average
// over each batch. A discriminator that cannot tell them apart (logits 0)
// scores 2 log 2.
autograd::Variable DiscriminatorLoss(const autograd::Variable& real_logits,
                                     const autograd::Variable& fake_logits);

// The generator's non-saturating loss: mean -log sigmoid(fake_logits).
autograd::Variable GeneratorLoss(const autograd::Variable& fake_logits);

struct GanOptions {
  std::int64_t latent_size = 8;
  std::int64_t hidden_size = 128;
  std::int64_t steps = 3000;
  std::int64_t batch_size = 128;
  float lr = 1e-3f;
  float beta1 = 0.5f;  // The usual Adam setting for GANs.
  std::int64_t num_samples = 2000;
  std::int64_t snapshot_every = 500;
  std::uint64_t seed = 0;
};

// Sample statistics for one fixed batch of noise, taken during training.
struct GanSnapshot {
  std::int64_t step = 0;
  float near_mode_fraction = 0;
  float largest_mode_share = 0;
};

struct GanResult {
  // Mean losses over each block of 100 steps.
  std::vector<float> discriminator_loss;
  std::vector<float> generator_loss;
  // Of `num_samples` generated points: the fraction within 3 standard
  // deviations of a mode, the fraction of those at each mode, and the number
  // of modes that get at least 2% of them.
  float near_mode_fraction = 0;
  std::vector<float> mode_share;
  std::int64_t modes_covered = 0;
  Tensor samples;  // [num_samples, 2].
  // Every `snapshot_every` steps and at the end. Samples sharpen as training
  // goes on while the largest mode's share grows: the generator trades
  // coverage for precision.
  std::vector<GanSnapshot> snapshots;
};

GanResult TrainGan(const GanOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_GAN_GAN_H_

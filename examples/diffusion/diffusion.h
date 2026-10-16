#ifndef EXAMPLES_DIFFUSION_DIFFUSION_H_
#define EXAMPLES_DIFFUSION_DIFFUSION_H_

// A denoising diffusion model (DDPM, Ho et al. 2020) on two-dimensional data:
// eight Gaussians on a ring.
// https://rayaq.ca/ml-models/diffusion-models
//
// The forward process adds Gaussian noise over T steps with variances
// beta_1..beta_T, so with alpha_bar_t = prod_{s <= t} (1 - beta_s)
//   x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps,  eps ~ N(0, I),
// and x_T is close to N(0, I). A network eps(x_t, t) learns to predict the
// noise with a plain MSE. Sampling runs the chain backwards from x_T ~ N(0, I):
//   x_{t-1} = (x_t - beta_t / sqrt(1 - alpha_bar_t) eps(x_t, t)) / sqrt(1 - beta_t)
//             + sqrt(beta_t) z,
// with no noise on the last step.

#include <cstdint>
#include <vector>

#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::examples {

struct NoiseSchedule {
  std::vector<float> betas;       // beta_t for t = 0..T-1 (step t + 1 above).
  std::vector<float> alpha_bars;  // prod_{s <= t} (1 - beta_s).

  std::int64_t steps() const { return static_cast<std::int64_t>(betas.size()); }
};

// Betas spaced linearly from `beta_start` to `beta_end` over `steps`.
NoiseSchedule LinearNoiseSchedule(std::int64_t steps, float beta_start, float beta_end);

// x_t = sqrt(alpha_bar_t) x0 + sqrt(1 - alpha_bar_t) eps row by row, for x0
// and eps [n, d] and one i32 timestep per row.
Tensor AddNoise(const NoiseSchedule& schedule, const Tensor& x0, const Tensor& eps,
                const Tensor& timesteps);

// Sinusoidal timestep features [n, dim] for i32 timesteps [n], as for
// transformer positions: sin(t w_k) and cos(t w_k) with
// w_k = 1 / 10000^(2k / dim) for k < dim / 2. `dim` must be even.
Tensor TimestepEmbedding(const Tensor& timesteps, std::int64_t dim);

inline constexpr std::int64_t kRingModes = 8;
inline constexpr float kRingRadius = 2.0f;
inline constexpr float kRingStddev = 0.1f;

// [n, 2] points from an equal mixture of N(mode_k, 0.1^2 I), mode_k at angle
// 2 pi k / 8 on the circle of radius 2.
Tensor MakeRingData(std::int64_t n, std::uint64_t seed);

// The index of the mode within 3 standard deviations of (x, y), or -1.
std::int64_t NearestRingMode(float x, float y);

// The fraction of [n, 2] `points` within 3 standard deviations of a mode and,
// if `mode_share` is not null, the fraction of those at each mode.
float NearRingModeFraction(const Tensor& points, std::vector<float>* mode_share);

struct DiffusionOptions {
  std::int64_t steps = 100;
  float beta_start = 1e-4f;
  float beta_end = 0.1f;
  std::int64_t embedding_size = 16;
  std::int64_t hidden_size = 128;
  std::int64_t train_size = 8192;
  std::int64_t epochs = 100;
  std::int64_t batch_size = 128;
  float lr = 3e-3f;  // Peak of a warmup-cosine schedule.
  std::int64_t num_samples = 2000;
  std::uint64_t seed = 0;
};

struct DiffusionResult {
  std::vector<float> epoch_loss;  // Noise-prediction MSE.
  // Of `num_samples` generated points: the fraction within 3 standard
  // deviations of a mode, and the fraction of those at each mode.
  float near_mode_fraction = 0;
  std::vector<float> mode_share;
  // The same fraction for N(0, I) points, the chain's starting distribution.
  float baseline_near_mode_fraction = 0;
  Tensor samples;  // [num_samples, 2].
};

DiffusionResult TrainDiffusion(const DiffusionOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_DIFFUSION_DIFFUSION_H_

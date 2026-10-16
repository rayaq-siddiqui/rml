#ifndef EXAMPLES_FLOW_MATCHING_FLOW_MATCHING_H_
#define EXAMPLES_FLOW_MATCHING_FLOW_MATCHING_H_

// Flow matching (Lipman et al. 2023; rectified flow, Liu et al. 2023) on the
// diffusion example's eight Gaussians on a ring.
// https://rayaq.ca/ml-models/flow-matching
//
// A noise point x0 ~ N(0, I) and a data point x1 are joined by the straight
// path x_t = (1 - t) x0 + t x1 for t in [0, 1], whose velocity is x1 - x0. A
// network v(x_t, t) regresses that velocity with a plain MSE; the minimiser is
// the average velocity of all paths through x_t, a field whose ODE
// dx/dt = v(x, t) carries N(0, I) to the data distribution. Sampling
// integrates the ODE from t = 0 to 1 with Euler steps: no noise is added, so
// a sample is a deterministic function of its starting point.

#include <cstdint>
#include <functional>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::examples {

// x_t = (1 - t) x0 + t x1 row by row, for x0 and x1 [n, d] and f32 t [n].
Tensor InterpolatePath(const Tensor& x0, const Tensor& x1, const Tensor& t);

// Fourier features [n, dim] of f32 times [n] in [0, 1]: sin(w_k t) and
// cos(w_k t) with w_k = pi 2^k for k < dim / 2. `dim` must be even.
Tensor TimeFeatures(const Tensor& t, std::int64_t dim);

// v(x, t) for a batch x [n, d] at one time t.
using VelocityField = std::function<Tensor(const Tensor& x, float t)>;

// Integrates dx/dt = v(x, t) from t = 0 to 1 in `steps` equal Euler steps.
Tensor IntegrateEuler(const VelocityField& velocity, Tensor x, std::int64_t steps);

struct FlowMatchingOptions {
  std::int64_t embedding_size = 8;
  std::int64_t hidden_size = 128;
  std::int64_t train_size = 8192;
  std::int64_t epochs = 100;
  std::int64_t batch_size = 128;
  float lr = 3e-3f;  // Peak of a warmup-cosine schedule.
  std::int64_t num_samples = 2000;
  // Euler step counts to sample with, each from the same starting noise.
  std::vector<std::int64_t> sample_steps = {1, 4, 32};
  std::uint64_t seed = 0;
};

struct FlowMatchingResult {
  std::vector<float> epoch_loss;  // Velocity MSE.
  // For each entry of `sample_steps`, the fraction of samples within 3
  // standard deviations of a ring mode.
  std::vector<float> near_mode_fraction;
  // For the most steps: the fraction of near-mode samples at each mode, and
  // the samples [num_samples, 2].
  std::vector<float> mode_share;
  Tensor samples;
};

FlowMatchingResult TrainFlowMatching(const FlowMatchingOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_FLOW_MATCHING_FLOW_MATCHING_H_

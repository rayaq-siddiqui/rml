#ifndef EXAMPLES_SSM_SSM_H_
#define EXAMPLES_SSM_SSM_H_

// A diagonal linear state-space model on the adding problem from
// examples/rnn, at four times the length the LSTM there was trained on.
// https://rayaq.ca/ml-models/state-space-models
//
// Each of N state channels evolves as
//   h_t = a * h_{t-1} + u_t,  0 < a < 1,
// a linear recurrence with one learned decay per channel. Because it is
// linear the whole sequence of states is also a convolution of the inputs
// with the kernel (1, a, a^2, ...), which is how S4 and Mamba-style models
// train in parallel; here the scan runs step by step and the test checks it
// against the convolution. A channel with a near 1 remembers for about
// 1 / (1 - a) steps, and its gradient does not pass through a squashing
// nonlinearity at every step, so long memories train where an RNN's vanish.
//
// The model is a per-step MLP encoder into N channels, the scan, and an MLP
// reading the final state; the encoder supplies the nonlinearity (here the
// product of value and marker) that the linear scan cannot.

#include <cstdint>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"

namespace rml::examples {

// h_t = a * h_{t-1} + u_t from h_{-1} = 0 for u [batch, time, N] and a [N];
// returns every state, [batch, time, N].
autograd::Variable DiagonalScan(const autograd::Variable& u, const autograd::Variable& a);

// The same states as a convolution: h_t = sum over s <= t of a^(t-s) u_s.
Tensor DiagonalConvolution(const Tensor& u, const Tensor& a);

struct SsmOptions {
  std::int64_t length = 200;
  std::int64_t state_size = 16;
  std::int64_t hidden_size = 32;
  std::int64_t train_size = 8000;
  std::int64_t test_size = 1000;
  std::int64_t epochs = 10;
  std::int64_t batch_size = 32;
  float lr = 1e-2f;
  std::uint64_t seed = 0;
};

struct SsmResult {
  std::vector<float> epoch_loss;  // Mean training MSE per epoch.
  float test_mse = 0;
  std::vector<float> decays;  // The learned a per channel, sorted.
};

SsmResult TrainSsm(const SsmOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_SSM_SSM_H_

#ifndef EXAMPLES_RNN_RNN_H_
#define EXAMPLES_RNN_RNN_H_

// A vanilla RNN next to an LSTM on the adding problem, a task that needs a
// long memory (Hochreiter and Schmidhuber 1997).
// https://rayaq.ca/ml-models/rnns-and-lstms
//
// Each step carries a value drawn from U[0, 1] and a marker bit. Exactly two
// steps are marked, one in each half of the sequence, and the target is the
// sum of their values. Predicting the mean, 1, scores a mean squared error of
// 1/6; doing better means remembering the first marked value across half
// the sequence while ignoring every other value, and the gradient that teaches
// this must travel back through all the steps in between.

#include <cstdint>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::examples {

struct AddingProblem {
  Tensor inputs;   // [n, length, 2]: value, marker
  Tensor targets;  // [n, 1]
};

AddingProblem MakeAddingProblem(std::int64_t n, std::int64_t length, std::uint64_t seed);

// The test error of always predicting the mean target.
inline constexpr float kAddingBaselineMse = 1.0f / 6.0f;

struct RnnOptions {
  std::int64_t length = 50;
  std::int64_t hidden_size = 16;
  std::int64_t train_size = 8000;
  std::int64_t test_size = 1000;
  std::int64_t epochs = 8;
  std::int64_t batch_size = 32;
  float lr = 3e-3f;
  float max_grad_norm = 1.0f;
  std::uint64_t seed = 0;
};

struct RnnResult {
  std::vector<float> lstm_epoch_loss;  // Mean training MSE per epoch.
  std::vector<float> rnn_epoch_loss;
  float lstm_test_mse = 0;
  float rnn_test_mse = 0;
};

// Trains both models on the same data with the same optimizer.
RnnResult TrainRnnAndLstm(const RnnOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_RNN_RNN_H_

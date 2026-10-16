#ifndef EXAMPLES_MLP_MLP_H_
#define EXAMPLES_MLP_MLP_H_

// A multilayer perceptron trained on a synthetic stand-in for MNIST.
// https://rayaq.ca/ml-models/training-loop
//
// SyntheticDigits draws 8x8 "images" of ten classes: each class is a fixed
// random stroke pattern, and each sample flips some of its pixels and adds
// Gaussian noise, so classes overlap and a linear model does worse than an
// MLP. Everything is seeded, so the same options give the same result.

#include <cstdint>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::examples {

struct Digits {
  Tensor images;  // [n, 64] f32
  Tensor labels;  // [n] i32
};

inline constexpr std::int64_t kDigitPixels = 64;
inline constexpr std::int64_t kDigitClasses = 10;

// `pattern_seed` fixes the class prototypes; `sample_seed` the draws, so a
// train and a test set share prototypes but not samples.
Digits SyntheticDigits(std::int64_t n, std::uint64_t pattern_seed, std::uint64_t sample_seed);

struct MlpOptions {
  std::int64_t train_size = 4000;
  std::int64_t test_size = 1000;
  std::int64_t hidden = 128;
  std::int64_t epochs = 8;
  std::int64_t batch_size = 64;
  float lr = 2e-3f;
  float weight_decay = 1e-4f;
  std::uint64_t seed = 0;
};

struct MlpResult {
  std::vector<float> epoch_loss;  // Mean training loss per epoch.
  float train_accuracy = 0;
  float test_accuracy = 0;
};

MlpResult TrainMlp(const MlpOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_MLP_MLP_H_

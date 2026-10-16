#ifndef EXAMPLES_CNN_CNN_H_
#define EXAMPLES_CNN_CNN_H_

// A small convolutional network next to an MLP on images where the position
// of the object carries no information.
// https://rayaq.ca/ml-models/cnns
//
// SyntheticGlyphs draws 12x12 images, each holding one of six 4x4 glyphs
// (bars, diagonals, a cross, a ring) at a random position over Gaussian
// noise. The CNN shares one set of filters across every position and pools
// away the location; the MLP has to learn each glyph separately at every
// place it can appear, so with the same data it generalizes worse.

#include <cstdint>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::examples {

struct Glyphs {
  Tensor images;  // [n, 1, 12, 12] f32
  Tensor labels;  // [n] i32
};

inline constexpr std::int64_t kGlyphImageSize = 12;
inline constexpr std::int64_t kGlyphClasses = 6;

Glyphs SyntheticGlyphs(std::int64_t n, std::uint64_t seed);

struct CnnOptions {
  std::int64_t train_size = 4000;
  std::int64_t test_size = 1000;
  std::int64_t epochs = 10;
  std::int64_t batch_size = 32;
  float lr = 5e-3f;
  std::uint64_t seed = 0;
};

struct CnnResult {
  std::vector<float> epoch_loss;  // The CNN's mean training loss per epoch.
  float cnn_test_accuracy = 0;
  float mlp_test_accuracy = 0;
  std::int64_t cnn_parameters = 0;
  std::int64_t mlp_parameters = 0;
};

// Trains both models on the same data with the same optimizer.
CnnResult TrainCnnAndMlp(const CnnOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_CNN_CNN_H_

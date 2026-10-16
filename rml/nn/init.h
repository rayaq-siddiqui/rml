#ifndef RML_NN_INIT_H_
#define RML_NN_INIT_H_

// Weight initializers. The goal of each scheme is to keep the variance of
// activations (forward) and gradients (backward) roughly constant from layer
// to layer, so a deep stack neither explodes nor vanishes at step 0.
// https://rayaq.ca/ml-models/initialization
//
// Weights follow the [out, in, ...] layout: fan_in = in * receptive field,
// fan_out = out * receptive field, where the receptive field is the product
// of the trailing dimensions (1 for a Linear weight).

#include <cstdint>

#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::nn {

struct Fans {
  std::int64_t fan_in;
  std::int64_t fan_out;
};
Fans ComputeFans(const Shape& shape);

enum class Nonlinearity { kLinear, kSigmoid, kTanh, kRelu, kLeakyRelu };

// The factor by which the nonlinearity shrinks the activation's standard
// deviation is undone by this gain: sqrt(2) for ReLU (it zeroes half the
// inputs), 5/3 for tanh, 1 for linear and sigmoid.
float Gain(Nonlinearity nonlinearity, float negative_slope = 0.01f);

// Glorot & Bengio (2010): Var(w) = gain^2 * 2 / (fan_in + fan_out), balancing
// the forward and the backward pass.
Tensor XavierUniform(const Shape& shape, random::Generator& gen, float gain = 1);
Tensor XavierNormal(const Shape& shape, random::Generator& gen, float gain = 1);

// He et al. (2015): Var(w) = gain^2 / fan_in, preserving the forward variance
// through ReLU layers.
Tensor KaimingUniform(const Shape& shape, random::Generator& gen,
                      Nonlinearity nonlinearity = Nonlinearity::kRelu);
Tensor KaimingNormal(const Shape& shape, random::Generator& gen,
                     Nonlinearity nonlinearity = Nonlinearity::kRelu);

}  // namespace rml::nn

#endif  // RML_NN_INIT_H_

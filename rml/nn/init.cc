#include "rml/nn/init.h"

#include <cmath>
#include <cstdint>
#include <string>

#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::nn {

Fans ComputeFans(const Shape& shape) {
  RML_CHECK(shape.rank() >= 1, "fans need a tensor of rank >= 1, got " + shape.ToString());
  if (shape.rank() == 1) return {shape[0], shape[0]};
  std::int64_t receptive = 1;
  for (int i = 2; i < shape.rank(); ++i) receptive *= shape[i];
  return {shape[1] * receptive, shape[0] * receptive};
}

float Gain(Nonlinearity nonlinearity, float negative_slope) {
  switch (nonlinearity) {
    case Nonlinearity::kLinear:
    case Nonlinearity::kSigmoid:
      return 1.0f;
    case Nonlinearity::kTanh:
      return 5.0f / 3.0f;
    case Nonlinearity::kRelu:
      return std::sqrt(2.0f);
    case Nonlinearity::kLeakyRelu:
      return std::sqrt(2.0f / (1.0f + negative_slope * negative_slope));
  }
  return 1.0f;
}

namespace {

// A uniform on [-a, a] has variance a^2 / 3.
Tensor UniformWithStd(const Shape& shape, random::Generator& gen, float stddev) {
  const float bound = std::sqrt(3.0f) * stddev;
  return random::Uniform(shape, gen, -bound, bound);
}

float XavierStd(const Shape& shape, float gain) {
  const Fans f = ComputeFans(shape);
  return gain * std::sqrt(2.0f / static_cast<float>(f.fan_in + f.fan_out));
}

float KaimingStd(const Shape& shape, Nonlinearity nonlinearity) {
  return Gain(nonlinearity) / std::sqrt(static_cast<float>(ComputeFans(shape).fan_in));
}

}  // namespace

Tensor XavierUniform(const Shape& shape, random::Generator& gen, float gain) {
  return UniformWithStd(shape, gen, XavierStd(shape, gain));
}

Tensor XavierNormal(const Shape& shape, random::Generator& gen, float gain) {
  return random::Normal(shape, gen, 0, XavierStd(shape, gain));
}

Tensor KaimingUniform(const Shape& shape, random::Generator& gen, Nonlinearity nonlinearity) {
  return UniformWithStd(shape, gen, KaimingStd(shape, nonlinearity));
}

Tensor KaimingNormal(const Shape& shape, random::Generator& gen, Nonlinearity nonlinearity) {
  return random::Normal(shape, gen, 0, KaimingStd(shape, nonlinearity));
}

}  // namespace rml::nn

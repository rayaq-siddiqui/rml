#include "rml/nn/init.h"

#include <cmath>
#include <cstdint>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::nn {
namespace {

float Variance(const Tensor& t) {
  const float mean = MeanAll(t);
  return MeanAll(Square(Add(t, -mean)));
}

TEST(InitTest, Fans) {
  EXPECT_EQ(ComputeFans(Shape{8, 3}).fan_in, 3);
  EXPECT_EQ(ComputeFans(Shape{8, 3}).fan_out, 8);
  const Fans conv = ComputeFans(Shape{16, 3, 5, 5});
  EXPECT_EQ(conv.fan_in, 3 * 25);
  EXPECT_EQ(conv.fan_out, 16 * 25);
  EXPECT_EQ(ComputeFans(Shape{7}).fan_in, 7);
}

TEST(InitTest, Gains) {
  EXPECT_FLOAT_EQ(Gain(Nonlinearity::kLinear), 1);
  EXPECT_FLOAT_EQ(Gain(Nonlinearity::kRelu), std::sqrt(2.0f));
  EXPECT_FLOAT_EQ(Gain(Nonlinearity::kTanh), 5.0f / 3.0f);
  EXPECT_FLOAT_EQ(Gain(Nonlinearity::kLeakyRelu, 0), std::sqrt(2.0f));
}

// 256 x 512 = 131072 samples: the sample variance is within ~1% of the target.
TEST(InitTest, VariancesMatchTheirFormulas) {
  const Shape shape{256, 512};
  random::Generator gen(42);
  const float xavier = 2.0f / (256 + 512);
  EXPECT_NEAR(Variance(XavierUniform(shape, gen)), xavier, 0.02f * xavier);
  EXPECT_NEAR(Variance(XavierNormal(shape, gen)), xavier, 0.02f * xavier);
  const float kaiming = 2.0f / 512;
  EXPECT_NEAR(Variance(KaimingUniform(shape, gen)), kaiming, 0.02f * kaiming);
  EXPECT_NEAR(Variance(KaimingNormal(shape, gen)), kaiming, 0.02f * kaiming);
}

TEST(InitTest, UniformStaysInsideItsBound) {
  random::Generator gen(1);
  Tensor w = XavierUniform(Shape{10, 30}, gen, 2.0f);
  const float bound = 2.0f * std::sqrt(6.0f / 40.0f);
  EXPECT_LE(MaxAll(Abs(w)), bound);
}

TEST(InitTest, SameSeedSameWeights) {
  random::Generator a(9);
  random::Generator b(9);
  EXPECT_TRUE(AllClose(KaimingNormal(Shape{4, 4}, a), KaimingNormal(Shape{4, 4}, b), 0, 0));
}

}  // namespace
}  // namespace rml::nn

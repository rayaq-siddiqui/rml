#include "rml/nn/normalization.h"

#include <cmath>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/grad_check.h"
#include "rml/autograd/variable.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::nn {
namespace {

TEST(LayerNormTest, RowsHaveZeroMeanAndUnitVariance) {
  random::Generator gen(0);
  Tensor x = Add(Mul(random::Normal(Shape{4, 16}, gen), 5.0f), 3.0f);
  LayerNorm norm(16);
  Tensor y = norm(Variable(x)).value();
  for (std::int64_t r = 0; r < 4; ++r) {
    Tensor row = y.Select(0, r);
    EXPECT_NEAR(MeanAll(row), 0, 1e-5f);
    EXPECT_NEAR(MeanAll(Square(row)), 1, 1e-3f);
  }
}

TEST(LayerNormTest, AffineAndNot) {
  LayerNorm affine(3);
  EXPECT_EQ(affine.NumParameters(), 6);
  LayerNorm plain(3, 1e-5f, /*affine=*/false);
  EXPECT_EQ(plain.NumParameters(), 0);
  Tensor x = Tensor::FromValues(Shape{1, 3}, {1, 2, 3});
  // mean 2, biased variance 2/3.
  const float s = 1 / std::sqrt(2.0f / 3 + 1e-5f);
  EXPECT_TRUE(AllClose(plain(Variable(x)).value(), Tensor::FromValues(Shape{1, 3}, {-s, 0, s})));
}

TEST(RMSNormTest, DividesByRootMeanSquare) {
  RMSNorm norm(2, 0);
  Tensor x = Tensor::FromValues(Shape{2, 2}, {3, 4, -1, 1});
  const float r0 = std::sqrt(12.5f);
  Tensor expected = Tensor::FromValues(Shape{2, 2}, {3 / r0, 4 / r0, -1, 1});
  EXPECT_TRUE(AllClose(norm(Variable(x)).value(), expected, 1e-6f));
}

TEST(NormalizationTest, NumericGradients) {
  random::Generator gen(2);
  Variable x(random::Normal(Shape{3, 5}, gen), /*requires_grad=*/true);
  LayerNorm ln(5);
  RMSNorm rms(5);
  // Move the affine parameters off their identity initialization so their
  // gradients are exercised away from a special point.
  for (Variable& p : ln.Parameters()) p.value().data<float>()[1] = 0.7f;
  rms.weight().value().data<float>()[2] = -1.5f;

  std::vector<Variable> vars = ln.Parameters();
  vars.push_back(x);
  Status status = autograd::GradCheckVariables([&] { return ln(x); }, vars);
  EXPECT_TRUE(status.ok()) << status.message();

  vars = rms.Parameters();
  vars.push_back(x);
  status = autograd::GradCheckVariables([&] { return rms(x); }, vars);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(NormalizationDeathTest, WrongWidth) {
  LayerNorm norm(4);
  EXPECT_DEATH(norm(Variable(Tensor::Zeros(Shape{2, 3}))), "last dimension 4");
}

}  // namespace
}  // namespace rml::nn

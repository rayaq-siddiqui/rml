#include "rml/nn/linear.h"

#include <cmath>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/grad_check.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matmul.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::nn {
namespace {

TEST(LinearTest, ComputesXWTransposePlusB) {
  random::Generator gen(3);
  Linear fc(3, 2, gen);
  EXPECT_EQ(fc.weight().shape(), (Shape{2, 3}));
  EXPECT_EQ(fc.bias().shape(), (Shape{2}));
  Tensor x = random::Normal(Shape{4, 3}, gen);
  Tensor expected = Add(linalg::MatMul(x, fc.weight().value().Transpose(0, 1)), fc.bias().value());
  EXPECT_TRUE(AllClose(fc(Variable(x)).value(), expected, 1e-6f));
}

TEST(LinearTest, InitialWeightsAreBoundedByOneOverSqrtFanIn) {
  random::Generator gen(3);
  Linear fc(100, 50, gen);
  EXPECT_LE(MaxAll(Abs(fc.weight().value())), 0.1f);
  EXPECT_LE(MaxAll(Abs(fc.bias().value())), 0.1f);
}

TEST(LinearTest, AppliesOverLeadingBatchAxes) {
  random::Generator gen(3);
  Linear fc(3, 5, gen, {.bias = false});
  EXPECT_FALSE(fc.bias().defined());
  EXPECT_EQ(fc.NumParameters(), 15);
  EXPECT_EQ(fc(Variable(Tensor::Zeros(Shape{2, 4, 3}))).shape(), (Shape{2, 4, 5}));
}

TEST(LinearTest, GradientsOfInputAndParameters) {
  random::Generator gen(4);
  Linear fc(3, 2, gen);
  Variable x(random::Normal(Shape{4, 3}, gen), /*requires_grad=*/true);
  std::vector<Variable> vars = fc.Parameters();
  vars.push_back(x);
  Status status = autograd::GradCheckVariables([&] { return fc(x); }, vars);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(LinearDeathTest, WrongInputWidth) {
  random::Generator gen(0);
  Linear fc(3, 2, gen);
  EXPECT_DEATH(fc(Variable(Tensor::Zeros(Shape{1, 4}))), "last dimension 3");
}

}  // namespace
}  // namespace rml::nn

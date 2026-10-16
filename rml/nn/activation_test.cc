#include "rml/nn/activation.h"

#include <cmath>
#include <memory>

#include "gtest/gtest.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/nn/module.h"

namespace rml::nn {
namespace {

TEST(ActivationTest, ModulesMatchTheirOps) {
  Variable x(Tensor::FromValues(Shape{4}, {-2, -0.5f, 0.5f, 2}));
  EXPECT_TRUE(AllClose(Relu()(x).value(), autograd::Relu(x).value(), 0, 0));
  EXPECT_TRUE(AllClose(Tanh()(x).value(), autograd::Tanh(x).value(), 0, 0));
  EXPECT_TRUE(AllClose(Sigmoid()(x).value(), autograd::Sigmoid(x).value(), 0, 0));
  EXPECT_TRUE(AllClose(Gelu()(x).value(), autograd::Gelu(x).value(), 0, 0));
  EXPECT_TRUE(AllClose(Silu()(x).value(), autograd::Silu(x).value(), 0, 0));
  EXPECT_EQ(Relu().NumParameters(), 0);
}

TEST(ActivationTest, ComposeInSequential) {
  Sequential seq({std::make_shared<Relu>(), std::make_shared<Tanh>()});
  Variable x(Tensor::FromValues(Shape{2}, {-1, 1}));
  EXPECT_TRUE(AllClose(seq(x).value(), Tensor::FromValues(Shape{2}, {0, std::tanh(1.0f)})));
}

}  // namespace
}  // namespace rml::nn

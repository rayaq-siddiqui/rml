#include "rml/autograd/function.h"

#include <memory>
#include <span>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/grad_check.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::autograd {
namespace {

class Cube : public Function {
 public:
  explicit Cube(float backward_scale = 3) : backward_scale_(backward_scale) {}
  std::string name() const override { return "Cube"; }
  Tensor Forward(std::span<const Tensor> in) override {
    x_ = in[0];
    return rml::Pow(x_, 3);
  }
  std::vector<Tensor> Backward(const Tensor& g) override {
    return {rml::Mul(g, rml::Mul(rml::Square(x_), backward_scale_))};
  }

 private:
  float backward_scale_;
  Tensor x_;
};

// x * y where only x gets a gradient.
class ScaleBy : public Function {
 public:
  Tensor Forward(std::span<const Tensor> in) override {
    y_ = in[1];
    return rml::Mul(in[0], in[1]);
  }
  std::vector<Tensor> Backward(const Tensor& g) override { return {rml::Mul(g, y_), Tensor()}; }

 private:
  Tensor y_;
};

const Tensor kInput = Tensor::FromValues(Shape{3}, {0.5f, -1.0f, 2.0f});

TEST(FunctionTest, RecordsOneNodeWithItsName) {
  Variable x(kInput, true);
  Variable y = Apply(std::make_shared<Cube>(), {x});
  ASSERT_NE(y.grad_fn(), nullptr);
  EXPECT_EQ(y.grad_fn()->name(), "Cube");
  EXPECT_TRUE(AllClose(y.value(), Tensor::FromValues(Shape{3}, {0.125f, -1, 8})));
}

TEST(FunctionTest, PassesGradCheck) {
  Status status =
      GradCheck([](std::span<const Variable> v) { return Apply(std::make_shared<Cube>(), {v[0]}); },
                std::vector<Tensor>{kInput});
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(FunctionTest, GradCheckRejectsAWrongBackward) {
  Status status = GradCheck(
      [](std::span<const Variable> v) { return Apply(std::make_shared<Cube>(2.0f), {v[0]}); },
      std::vector<Tensor>{kInput});
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.message().find("input 0"), std::string::npos) << status.message();
}

TEST(FunctionTest, UndefinedGradientMeansNone) {
  Variable x(kInput, true);
  Variable y(Tensor::Full(Shape{3}, 2), true);
  SumAll(Apply(std::make_shared<ScaleBy>(), {x, y})).Backward();
  EXPECT_TRUE(AllClose(x.grad(), Tensor::Full(Shape{3}, 2)));
  EXPECT_FALSE(y.grad().defined());
}

TEST(FunctionTest, ForwardRunsWithoutRecording) {
  class Probe : public Function {
   public:
    Tensor Forward(std::span<const Tensor> in) override {
      grad_enabled = IsGradEnabled();
      return in[0];
    }
    std::vector<Tensor> Backward(const Tensor& g) override { return {g}; }
    bool grad_enabled = true;
  };
  auto probe = std::make_shared<Probe>();
  Variable x(kInput, true);
  Apply(probe, {x});
  EXPECT_FALSE(probe->grad_enabled);
  EXPECT_TRUE(IsGradEnabled());
}

TEST(GradCheckTest, RejectsAnOutputThatDoesNotRequireGrad) {
  Status status = GradCheck([](std::span<const Variable> v) { return v[0].Detach(); },
                            std::vector<Tensor>{kInput});
  EXPECT_EQ(status.code(), StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::autograd

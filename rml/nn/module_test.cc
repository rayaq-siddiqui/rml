#include "rml/nn/module.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/nn/linear.h"
#include "rml/random/philox.h"

namespace rml::nn {
namespace {

class Mlp : public UnaryModule {
 public:
  explicit Mlp(random::Generator& gen)
      : fc1_(RegisterModule("fc1", std::make_shared<Linear>(3, 4, gen))),
        fc2_(RegisterModule("fc2", std::make_shared<Linear>(4, 2, gen))),
        scale_(RegisterParameter("scale", Tensor::Full(Shape{2}, 1))) {
    RegisterBuffer("steps", Tensor::Zeros(Shape{1}));
  }

  Variable Forward(const Variable& x) override {
    return fc2_->Forward(autograd::Relu(fc1_->Forward(x))) * scale_;
  }

 private:
  std::shared_ptr<Linear> fc1_;
  std::shared_ptr<Linear> fc2_;
  Variable scale_;
};

std::vector<std::string> Names(const Module& m) {
  std::vector<std::string> names;
  for (const auto& [name, param] : m.NamedParameters()) names.push_back(name);
  return names;
}

TEST(ModuleTest, NamedParametersAreDottedPathsInRegistrationOrder) {
  random::Generator gen(0);
  Mlp mlp(gen);
  EXPECT_EQ(Names(mlp), (std::vector<std::string>{"scale", "fc1.weight", "fc1.bias", "fc2.weight",
                                                  "fc2.bias"}));
  EXPECT_EQ(mlp.NumParameters(), 2 + 3 * 4 + 4 + 4 * 2 + 2);
  ASSERT_EQ(mlp.NamedBuffers().size(), 1u);
  EXPECT_EQ(mlp.NamedBuffers()[0].first, "steps");
}

TEST(ModuleTest, ParametersShareStateWithTheModule) {
  random::Generator gen(0);
  Mlp mlp(gen);
  Variable x(Tensor::Full(Shape{5, 3}, 0.5f));
  autograd::SumAll(mlp(x)).Backward();
  for (const Variable& p : mlp.Parameters()) EXPECT_TRUE(p.grad().defined());
  mlp.ZeroGrad();
  for (const Variable& p : mlp.Parameters()) EXPECT_FALSE(p.grad().defined());

  mlp.Parameters()[0].value().data<float>()[0] = 7;
  EXPECT_EQ(mlp.NamedParameters()[0].second.value().data<float>()[0], 7);
}

TEST(CopyParametersTest, CopiesValuesNotStorage) {
  random::Generator gen_a(1);
  random::Generator gen_b(2);
  Mlp a(gen_a);
  Mlp b(gen_b);
  a.NamedBuffers()[0].second.data<float>()[0] = 3;
  const Variable x(Tensor::Full(Shape{5, 3}, 0.5f));
  CopyParameters(a, b);
  const Tensor ya = a(x).value();
  const Tensor yb = b(x).value();
  for (std::int64_t i = 0; i < ya.numel(); ++i) {
    EXPECT_EQ(ya.data<float>()[i], yb.data<float>()[i]);
  }
  EXPECT_EQ(b.NamedBuffers()[0].second.data<float>()[0], 3);
  b.Parameters()[0].value().data<float>()[0] = 9;
  EXPECT_EQ(a.Parameters()[0].value().data<float>()[0], 1);
}

TEST(CopyParametersDeathTest, MismatchedModules) {
  random::Generator gen(0);
  Mlp mlp(gen);
  Linear linear(3, 4, gen);
  EXPECT_DEATH(CopyParameters(mlp, linear), "parameter counts differ");
}

TEST(ModuleTest, TrainAndEvalPropagateToChildren) {
  random::Generator gen(0);
  Sequential seq;
  auto inner = std::make_shared<Sequential>();
  inner->Append(std::make_shared<Linear>(2, 2, gen));
  seq.Append(inner);
  EXPECT_TRUE(seq.is_training());
  seq.Eval();
  EXPECT_FALSE(seq.is_training());
  EXPECT_FALSE((*inner)[0].is_training());
  seq.Train();
  EXPECT_TRUE((*inner)[0].is_training());
}

TEST(SequentialTest, AppliesLayersInOrderAndNamesThemByIndex) {
  random::Generator gen(0);
  Sequential seq({std::make_shared<Linear>(3, 4, gen),
                  std::make_shared<Lambda>([](const Variable& v) { return autograd::Tanh(v); }),
                  std::make_shared<Linear>(4, 1, gen, LinearOptions{.bias = false})});
  EXPECT_EQ(seq.size(), 3u);
  EXPECT_EQ(Names(seq), (std::vector<std::string>{"0.weight", "0.bias", "2.weight"}));
  Variable x(Tensor::Full(Shape{2, 3}, 1));
  EXPECT_EQ(seq(x).shape(), (Shape{2, 1}));
}

class Twice : public Module {
 public:
  Twice() {
    RegisterParameter("w", Tensor::Zeros(Shape{1}));
    RegisterParameter("w", Tensor::Zeros(Shape{1}));
  }
};

TEST(ModuleDeathTest, DuplicateParameterName) { EXPECT_DEATH(Twice(), "registered twice"); }

}  // namespace
}  // namespace rml::nn

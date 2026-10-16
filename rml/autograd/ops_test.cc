#include "rml/autograd/ops.h"

#include <cstdint>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/grad_check.h"
#include "rml/autograd/variable.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::autograd {
namespace {

// Uniform in [lo, hi), fixed seed.
Tensor Random(const Shape& shape, float lo = -1, float hi = 1, std::uint32_t seed = 1) {
  Tensor t = Tensor::Empty(shape);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  float* p = t.data<float>();
  for (std::int64_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
  return t;
}

// Uniform magnitude in [0.2, 1), random sign: keeps away from the kinks of
// Relu, Abs and Clamp at 0.
Tensor AwayFromZero(const Shape& shape, std::uint32_t seed = 2) {
  Tensor t = Random(shape, 0.2f, 1.0f, seed);
  std::mt19937 rng(seed + 100);
  float* p = t.data<float>();
  for (std::int64_t i = 0; i < t.numel(); ++i) {
    if (rng() & 1) p[i] = -p[i];
  }
  return t;
}

void ExpectGradOk(const GradCheckFn& fn, std::vector<Tensor> inputs,
                  GradCheckOptions options = {}) {
  Status status = GradCheck(fn, inputs, options);
  EXPECT_TRUE(status.ok()) << status.message();
}

using Unary = Variable (*)(const Variable&);

struct UnaryCase {
  const char* name;
  Unary op;
  float lo;
  float hi;
};

class UnaryGradTest : public ::testing::TestWithParam<UnaryCase> {};

TEST_P(UnaryGradTest, MatchesNumericGradient) {
  const UnaryCase& c = GetParam();
  ExpectGradOk([&](std::span<const Variable> v) { return c.op(v[0]); },
               {Random(Shape{3, 4}, c.lo, c.hi)});
}

INSTANTIATE_TEST_SUITE_P(
    Ops, UnaryGradTest,
    ::testing::Values(UnaryCase{"Neg", &Neg, -1, 1}, UnaryCase{"Exp", &Exp, -1, 1},
                      UnaryCase{"Log", &Log, 0.5f, 2}, UnaryCase{"Sqrt", &Sqrt, 0.5f, 2},
                      UnaryCase{"Square", &Square, -1, 1}, UnaryCase{"Tanh", &Tanh, -2, 2},
                      UnaryCase{"Sigmoid", &Sigmoid, -3, 3}, UnaryCase{"Silu", &Silu, -3, 3},
                      UnaryCase{"Gelu", &Gelu, -3, 3}),
    [](const ::testing::TestParamInfo<UnaryCase>& param_info) { return param_info.param.name; });

TEST(OpsGradTest, KinkedUnaryOpsAwayFromTheKink) {
  Tensor x = AwayFromZero(Shape{3, 4});
  ExpectGradOk([](std::span<const Variable> v) { return Relu(v[0]); }, {x});
  ExpectGradOk([](std::span<const Variable> v) { return Abs(v[0]); }, {x});
  ExpectGradOk([](std::span<const Variable> v) { return Clamp(v[0], -0.5f, 0.5f); },
               {Tensor::FromValues(Shape{4}, {-0.9f, -0.3f, 0.1f, 0.8f})});
}

TEST(OpsGradTest, Pow) {
  ExpectGradOk([](std::span<const Variable> v) { return Pow(v[0], 2.5f); },
               {Random(Shape{5}, 0.5f, 2)});
  ExpectGradOk([](std::span<const Variable> v) { return Pow(v[0], -1.0f); },
               {Random(Shape{5}, 0.5f, 2)});
}

TEST(OpsGradTest, BinaryOpsWithBroadcasting) {
  Tensor a = Random(Shape{2, 3, 4}, -1, 1, 3);
  Tensor b = Random(Shape{3, 1}, 0.5f, 1.5f, 4);
  ExpectGradOk([](std::span<const Variable> v) { return Add(v[0], v[1]); }, {a, b});
  ExpectGradOk([](std::span<const Variable> v) { return Sub(v[0], v[1]); }, {a, b});
  ExpectGradOk([](std::span<const Variable> v) { return Mul(v[0], v[1]); }, {a, b});
  ExpectGradOk([](std::span<const Variable> v) { return Div(v[0], v[1]); }, {a, b});
  ExpectGradOk([](std::span<const Variable> v) { return Div(v[1], v[0] * v[0] + 1.0f); }, {a, b});
}

TEST(OpsGradTest, MaximumMinimumAwayFromTies) {
  Tensor a = Tensor::FromValues(Shape{4}, {0.1f, -0.7f, 0.9f, -0.2f});
  Tensor b = Tensor::FromValues(Shape{4}, {0.6f, -0.1f, 0.3f, -0.8f});
  ExpectGradOk([](std::span<const Variable> v) { return Maximum(v[0], v[1]); }, {a, b});
  ExpectGradOk([](std::span<const Variable> v) { return Minimum(v[0], v[1]); }, {a, b});
}

TEST(OpsGradTest, MaximumTieSendsGradientToTheFirstOperand) {
  Variable a(Tensor::Scalar(1), true);
  Variable b(Tensor::Scalar(1), true);
  Maximum(a, b).Backward();
  EXPECT_FLOAT_EQ(a.grad().Item(), 1);
  EXPECT_FLOAT_EQ(b.grad().Item(), 0);
}

TEST(OpsGradTest, ScalarOperandsAndOperators) {
  Tensor a = Random(Shape{3});
  Tensor b = Random(Shape{3}, 0.5f, 1.5f, 5);
  ExpectGradOk(
      [](std::span<const Variable> v) {
        return (v[0] * 2.0f + 1.0f) * v[1] - v[0] / v[1] - (-v[0]) + 3.0f / v[1] - 2.0f * v[0];
      },
      {a, b});
}

TEST(OpsGradTest, Reductions) {
  Tensor x = Random(Shape{2, 3, 4});
  for (int axis : {0, 1, 2, -1}) {
    for (bool keep : {false, true}) {
      SCOPED_TRACE(testing::Message() << "axis " << axis << " keep_dim " << keep);
      ExpectGradOk([=](std::span<const Variable> v) { return Sum(v[0], axis, keep); }, {x});
      ExpectGradOk([=](std::span<const Variable> v) { return Mean(v[0], axis, keep); }, {x});
    }
  }
  ExpectGradOk([](std::span<const Variable> v) { return SumAll(v[0]); }, {x});
  ExpectGradOk([](std::span<const Variable> v) { return MeanAll(v[0]); }, {x});
}

TEST(OpsGradTest, SoftmaxAndLogSoftmax) {
  Tensor x = Random(Shape{3, 5}, -2, 2);
  for (int axis : {0, 1}) {
    ExpectGradOk([=](std::span<const Variable> v) { return Softmax(v[0], axis); }, {x});
    ExpectGradOk([=](std::span<const Variable> v) { return LogSoftmax(v[0], axis); }, {x});
  }
}

TEST(OpsGradTest, MatMulShapes) {
  struct Case {
    Shape a, b;
  };
  for (const Case& c :
       {Case{Shape{3, 4}, Shape{4, 5}}, Case{Shape{4}, Shape{4, 5}}, Case{Shape{3, 4}, Shape{4}},
        Case{Shape{4}, Shape{4}}, Case{Shape{2, 3, 4}, Shape{4, 5}},
        Case{Shape{3, 4}, Shape{2, 4, 5}}, Case{Shape{2, 1, 3, 4}, Shape{3, 4, 2}}}) {
    SCOPED_TRACE(c.a.ToString() + " @ " + c.b.ToString());
    ExpectGradOk([](std::span<const Variable> v) { return MatMul(v[0], v[1]); },
                 {Random(c.a, -1, 1, 6), Random(c.b, -1, 1, 7)});
  }
}

TEST(OpsGradTest, ViewOps) {
  Tensor x = Random(Shape{2, 3, 4});
  ExpectGradOk([](std::span<const Variable> v) { return Reshape(v[0], Shape{6, 4}); }, {x});
  ExpectGradOk([](std::span<const Variable> v) { return Transpose(v[0], 0, 2); }, {x});
  ExpectGradOk([](std::span<const Variable> v) { return Permute(v[0], {2, 0, 1}); }, {x});
  ExpectGradOk([](std::span<const Variable> v) { return Slice(v[0], 2, 1, 4, 2); }, {x});
  ExpectGradOk([](std::span<const Variable> v) { return Select(v[0], 1, 2); }, {x});
  ExpectGradOk([](std::span<const Variable> v) { return Unsqueeze(v[0], 1); }, {x});
  ExpectGradOk([](std::span<const Variable> v) { return Squeeze(v[0], 1); },
               {Random(Shape{3, 1, 2})});
  ExpectGradOk([](std::span<const Variable> v) { return Expand(v[0], Shape{2, 3, 4}); },
               {Random(Shape{3, 1})});
  // A non-contiguous input to Reshape takes the copying path.
  ExpectGradOk(
      [](std::span<const Variable> v) { return Reshape(Transpose(v[0], 0, 1), Shape{12}); },
      {Random(Shape{3, 4})});
}

TEST(OpsGradTest, IndexSelectWithRepeatedIndices) {
  std::vector<std::int32_t> ids = {2, 0, 2, 3, 2, 1};
  Tensor index = Tensor::FromValues<std::int32_t>(Shape{2, 3}, ids);
  ExpectGradOk([&](std::span<const Variable> v) { return IndexSelect(v[0], 0, index); },
               {Random(Shape{4, 3})});
  ExpectGradOk([&](std::span<const Variable> v) { return IndexSelect(v[0], -1, index); },
               {Random(Shape{2, 4})});
}

TEST(OpsGradTest, Concat) {
  ExpectGradOk([](std::span<const Variable> v) { return Concat(v, 1); },
               {Random(Shape{2, 1, 3}, -1, 1, 4), Random(Shape{2, 3, 3}, -1, 1, 5),
                Random(Shape{2, 2, 3}, -1, 1, 6)});
  ExpectGradOk([](std::span<const Variable> v) { return Concat(v, -1); },
               {Random(Shape{3, 2}, -1, 1, 7), Random(Shape{3, 1}, -1, 1, 8)});
}

TEST(OpsGradTest, ComposedNetworkLayer) {
  // A two-layer MLP with a softmax cross-entropy-like head.
  Tensor x = Random(Shape{4, 3}, -1, 1, 8);
  Tensor w1 = Random(Shape{3, 5}, -1, 1, 9);
  Tensor b1 = Random(Shape{5}, -1, 1, 10);
  Tensor w2 = Random(Shape{5, 2}, -1, 1, 11);
  ExpectGradOk(
      [](std::span<const Variable> v) {
        Variable h = Tanh(MatMul(v[0], v[1]) + v[2]);
        return MeanAll(Neg(Select(LogSoftmax(MatMul(h, v[3]), 1), 1, 0)));
      },
      {x, w1, b1, w2});
}

TEST(GradCheckTest, ExistingVariablesArePerturbedInPlaceAndRestored) {
  Variable w(Random(Shape{2, 3}), /*requires_grad=*/true);
  Variable b(Random(Shape{3}, -1, 1, 5), /*requires_grad=*/true);
  const Tensor before = w.value().Clone();
  Tensor x = Random(Shape{4, 2}, -1, 1, 6);
  std::vector<Variable> vars = {w, b};
  Status status = GradCheckVariables([&] { return Tanh(MatMul(Variable(x), w) + b); }, vars);
  EXPECT_TRUE(status.ok()) << status.message();
  EXPECT_TRUE(AllClose(w.value(), before, 0, 0));
  EXPECT_TRUE(w.grad().defined());
}

TEST(SumToTest, ReducesBroadcastAxes) {
  Tensor g = Tensor::Full(Shape{2, 3, 4}, 1);
  EXPECT_TRUE(AllClose(internal::SumTo(g, Shape{3, 1}), Tensor::Full(Shape{3, 1}, 8)));
  EXPECT_TRUE(AllClose(internal::SumTo(g, Shape{}), Tensor::Scalar(24)));
  EXPECT_TRUE(AllClose(internal::SumTo(g, Shape{2, 3, 4}), g));
}

}  // namespace
}  // namespace rml::autograd

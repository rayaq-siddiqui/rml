#include "rml/nn/recurrent.h"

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

float Sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

// Row `r` of w x + w_h h + b, for one batch element.
float Affine(const Tensor& w_ih, const Tensor& w_hh, const Tensor& b, const Tensor& x,
             const Tensor& h, std::int64_t n, std::int64_t r) {
  float sum = b.At<float>({r});
  for (std::int64_t j = 0; j < x.dim(1); ++j) sum += w_ih.At<float>({r, j}) * x.At<float>({n, j});
  for (std::int64_t j = 0; j < h.dim(1); ++j) sum += w_hh.At<float>({r, j}) * h.At<float>({n, j});
  return sum;
}

TEST(RnnCellTest, MatchesTheDefinition) {
  random::Generator gen(1);
  RnnCell cell(3, 4, gen);
  const Tensor x = random::Normal(Shape{2, 3}, gen);
  const Tensor h = random::Normal(Shape{2, 4}, gen);
  const Tensor y = cell.Forward(Variable(x), Variable(h)).value();
  const std::vector<Variable> p = cell.Parameters();  // weight_ih, weight_hh, bias.
  Tensor expected = Tensor::Zeros(Shape{2, 4});
  for (std::int64_t n = 0; n < 2; ++n) {
    for (std::int64_t r = 0; r < 4; ++r) {
      expected.data<float>()[n * 4 + r] =
          std::tanh(Affine(p[0].value(), p[1].value(), p[2].value(), x, h, n, r));
    }
  }
  EXPECT_TRUE(AllClose(y, expected, 1e-5f, 1e-6f));
}

TEST(LstmCellTest, MatchesTheDefinition) {
  random::Generator gen(2);
  constexpr std::int64_t kH = 3;
  LstmCell cell(2, kH, gen);
  const Tensor x = random::Normal(Shape{2, 2}, gen);
  const Tensor h = random::Normal(Shape{2, kH}, gen);
  const Tensor c = random::Normal(Shape{2, kH}, gen);
  const LstmState next = cell.Forward(Variable(x), {Variable(h), Variable(c)});
  Tensor expected_h = Tensor::Zeros(Shape{2, kH});
  Tensor expected_c = Tensor::Zeros(Shape{2, kH});
  const Tensor& w_ih = cell.weight_ih().value();
  const Tensor& w_hh = cell.weight_hh().value();
  const Tensor& b = cell.bias().value();
  for (std::int64_t n = 0; n < 2; ++n) {
    for (std::int64_t r = 0; r < kH; ++r) {
      const float i = Sigmoid(Affine(w_ih, w_hh, b, x, h, n, r));
      const float f = Sigmoid(Affine(w_ih, w_hh, b, x, h, n, kH + r));
      const float g = std::tanh(Affine(w_ih, w_hh, b, x, h, n, 2 * kH + r));
      const float o = Sigmoid(Affine(w_ih, w_hh, b, x, h, n, 3 * kH + r));
      const float c_next = f * c.At<float>({n, r}) + i * g;
      expected_c.data<float>()[n * kH + r] = c_next;
      expected_h.data<float>()[n * kH + r] = o * std::tanh(c_next);
    }
  }
  EXPECT_TRUE(AllClose(next.c.value(), expected_c, 1e-5f, 1e-6f));
  EXPECT_TRUE(AllClose(next.h.value(), expected_h, 1e-5f, 1e-6f));
}

TEST(LstmCellTest, ForgetBiasStartsAtOne) {
  random::Generator gen(3);
  LstmCell cell(2, 5, gen);
  const Tensor& b = cell.bias().value();
  for (std::int64_t r = 0; r < 20; ++r) {
    if (r >= 5 && r < 10) {
      EXPECT_EQ(b.At<float>({r}), 1.0f) << r;
    } else {
      EXPECT_LE(std::abs(b.At<float>({r})), 1.0f / std::sqrt(5.0f)) << r;
    }
  }
}

TEST(RnnTest, GradientsThroughTime) {
  random::Generator gen(4);
  Rnn rnn(2, 3, gen);
  Variable x(random::Normal(Shape{2, 3, 2}, gen), /*requires_grad=*/true);
  std::vector<Variable> vars = rnn.Parameters();
  vars.push_back(x);
  const Status status = autograd::GradCheckVariables([&] { return rnn(x); }, vars);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(LstmTest, GradientsThroughTime) {
  random::Generator gen(5);
  Lstm lstm(2, 3, gen);
  Variable x(random::Normal(Shape{2, 3, 2}, gen), /*requires_grad=*/true);
  std::vector<Variable> vars = lstm.Parameters();
  vars.push_back(x);
  const Status status = autograd::GradCheckVariables([&] { return lstm(x); }, vars);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(RnnTest, StateCarriesAcrossChunks) {
  random::Generator gen(6);
  Rnn rnn(3, 4, gen);
  const Tensor x = random::Normal(Shape{2, 5, 3}, gen);
  const Tensor whole = rnn(Variable(x)).value();
  ASSERT_EQ(whole.shape(), (Shape{2, 5, 4}));
  Variable h;
  const Tensor first = rnn.Forward(Variable(x.Slice(1, 0, 2)), h).value();
  const Tensor second = rnn.Forward(Variable(x.Slice(1, 2, 5)), h).value();
  EXPECT_TRUE(AllClose(first, whole.Slice(1, 0, 2), 1e-6f, 1e-7f));
  EXPECT_TRUE(AllClose(second, whole.Slice(1, 2, 5), 1e-6f, 1e-7f));
  EXPECT_TRUE(AllClose(h.value(), whole.Select(1, 4), 1e-6f, 1e-7f));
}

TEST(LstmTest, StateCarriesAcrossChunks) {
  random::Generator gen(7);
  Lstm lstm(3, 4, gen);
  const Tensor x = random::Normal(Shape{2, 5, 3}, gen);
  const Tensor whole = lstm(Variable(x)).value();
  ASSERT_EQ(whole.shape(), (Shape{2, 5, 4}));
  LstmState state;
  const Tensor first = lstm.Forward(Variable(x.Slice(1, 0, 3)), state).value();
  const Tensor second = lstm.Forward(Variable(x.Slice(1, 3, 5)), state).value();
  EXPECT_TRUE(AllClose(first, whole.Slice(1, 0, 3), 1e-6f, 1e-7f));
  EXPECT_TRUE(AllClose(second, whole.Slice(1, 3, 5), 1e-6f, 1e-7f));
  EXPECT_TRUE(AllClose(state.h.value(), whole.Select(1, 4), 1e-6f, 1e-7f));
  EXPECT_EQ(state.c.shape(), (Shape{2, 4}));
}

TEST(RecurrentDeathTest, RejectsBadShapes) {
  random::Generator gen(0);
  Rnn rnn(3, 4, gen);
  Lstm lstm(3, 4, gen);
  EXPECT_DEATH(rnn(Variable(Tensor::Zeros(Shape{2, 3}))), "batch, time");
  EXPECT_DEATH(lstm(Variable(Tensor::Zeros(Shape{2, 5, 2}))), "batch, time");
  Variable h(Tensor::Zeros(Shape{2, 3}));
  EXPECT_DEATH(rnn.Forward(Variable(Tensor::Zeros(Shape{2, 5, 3})), h), "recurrent cell expects");
}

}  // namespace
}  // namespace rml::nn

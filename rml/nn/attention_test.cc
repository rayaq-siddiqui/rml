#include "rml/nn/attention.h"

#include <cmath>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/grad_check.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::nn {
namespace {

TEST(CausalMaskTest, BlocksFutureKeys) {
  Tensor mask = CausalMask(3, 3);
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<float> expected = {0, -inf, -inf, 0, 0, -inf, 0, 0, 0};
  for (int i = 0; i < 9; ++i) EXPECT_EQ(mask.data<float>()[i], expected[i]) << i;
}

TEST(CausalMaskTest, QueriesAlignToTheEndOfACachedPrefix) {
  Tensor mask = CausalMask(2, 4);
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<float> expected = {0, 0, 0, -inf, 0, 0, 0, 0};
  for (int i = 0; i < 8; ++i) EXPECT_EQ(mask.data<float>()[i], expected[i]) << i;
}

TEST(ScaledDotProductAttentionTest, MatchesTheFormulaWritten) {
  random::Generator gen(1);
  Tensor q = random::Normal(Shape{3, 4}, gen);
  Tensor k = random::Normal(Shape{5, 4}, gen);
  Tensor v = random::Normal(Shape{5, 2}, gen);
  Tensor out = ScaledDotProductAttention(Variable(q), Variable(k), Variable(v), false).value();
  ASSERT_EQ(out.shape(), (Shape{3, 2}));
  for (int i = 0; i < 3; ++i) {
    std::vector<double> w(5);
    double total = 0;
    for (int j = 0; j < 5; ++j) {
      double s = 0;
      for (int d = 0; d < 4; ++d) s += q.data<float>()[i * 4 + d] * k.data<float>()[j * 4 + d];
      w[j] = std::exp(s / 2);
      total += w[j];
    }
    for (int c = 0; c < 2; ++c) {
      double expected = 0;
      for (int j = 0; j < 5; ++j) expected += w[j] / total * v.data<float>()[j * 2 + c];
      EXPECT_NEAR(out.data<float>()[i * 2 + c], expected, 1e-5);
    }
  }
}

TEST(ScaledDotProductAttentionTest, FirstCausalQuerySeesOnlyTheFirstValue) {
  random::Generator gen(2);
  Variable q(random::Normal(Shape{2, 4, 8}, gen));
  Variable k(random::Normal(Shape{2, 4, 8}, gen));
  Variable v(random::Normal(Shape{2, 4, 8}, gen));
  Tensor out = ScaledDotProductAttention(q, k, v, true).value();
  EXPECT_TRUE(AllClose(out.Select(1, 0).Contiguous(), v.value().Select(1, 0).Contiguous()));
}

TEST(ScaledDotProductAttentionTest, Gradients) {
  random::Generator gen(3);
  std::vector<Tensor> inputs = {random::Normal(Shape{2, 3, 4}, gen),
                                random::Normal(Shape{2, 3, 4}, gen),
                                random::Normal(Shape{2, 3, 2}, gen)};
  for (bool causal : {false, true}) {
    Status status = autograd::GradCheck(
        [causal](std::span<const Variable> in) {
          return ScaledDotProductAttention(in[0], in[1], in[2], causal);
        },
        inputs);
    EXPECT_TRUE(status.ok()) << "causal=" << causal << ": " << status.message();
  }
}

TEST(MultiheadAttentionTest, KeepsShapeAndCountsParameters) {
  random::Generator gen(4);
  MultiheadAttention attn(8, 2, gen);
  EXPECT_EQ(attn.NumParameters(), 8 * 24 + 24 + 8 * 8 + 8);
  EXPECT_EQ(attn(Variable(Tensor::Zeros(Shape{3, 5, 8}))).shape(), (Shape{3, 5, 8}));
}

TEST(MultiheadAttentionTest, CausalOutputIgnoresLaterTokens) {
  random::Generator gen(5);
  MultiheadAttention attn(8, 2, gen);
  Tensor x = random::Normal(Shape{1, 6, 8}, gen);
  Tensor changed = x.Clone();
  for (int i = 4 * 8; i < 6 * 8; ++i) changed.data<float>()[i] += 1;
  Tensor a = attn(Variable(x)).value();
  Tensor b = attn(Variable(changed)).value();
  EXPECT_TRUE(AllClose(a.Slice(1, 0, 4).Contiguous(), b.Slice(1, 0, 4).Contiguous(), 0, 1e-6f));
  EXPECT_FALSE(AllClose(a.Slice(1, 4, 6).Contiguous(), b.Slice(1, 4, 6).Contiguous()));
}

TEST(MultiheadAttentionTest, BidirectionalOutputSeesLaterTokens) {
  random::Generator gen(5);
  MultiheadAttention attn(8, 2, gen, {.causal = false});
  Tensor x = random::Normal(Shape{1, 6, 8}, gen);
  Tensor changed = x.Clone();
  for (int i = 5 * 8; i < 6 * 8; ++i) changed.data<float>()[i] += 1;
  Tensor a = attn(Variable(x)).value().Select(1, 0).Contiguous();
  Tensor b = attn(Variable(changed)).value().Select(1, 0).Contiguous();
  EXPECT_FALSE(AllClose(a, b));
}

TEST(MultiheadAttentionTest, GradientsOfInputAndParameters) {
  random::Generator gen(6);
  MultiheadAttention attn(4, 2, gen);
  Variable x(random::Normal(Shape{2, 3, 4}, gen), /*requires_grad=*/true);
  std::vector<Variable> vars = attn.Parameters();
  vars.push_back(x);
  Status status = autograd::GradCheckVariables([&] { return attn(x); }, vars);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(MultiheadAttentionDeathTest, HeadsMustDivideTheWidth) {
  random::Generator gen(0);
  EXPECT_DEATH(MultiheadAttention(6, 4, gen), "not divisible");
}

}  // namespace
}  // namespace rml::nn

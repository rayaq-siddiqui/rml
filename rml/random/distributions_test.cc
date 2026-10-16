#include "rml/random/distributions.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <numbers>
#include <span>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::random {
namespace {

double Mean(const Tensor& t) { return MeanAll(t); }

double Variance(const Tensor& t) {
  double m = Mean(t);
  return MeanAll(Square(Add(t, static_cast<float>(-m))));
}

TEST(SamplingTest, UniformRangeMomentsAndSeed) {
  Generator gen(10);
  Tensor u = Uniform(Shape{200, 500}, gen, -2, 4);
  EXPECT_EQ(u.shape(), (Shape{200, 500}));
  EXPECT_GE(-MaxAll(Neg(u)), -2.0f);
  EXPECT_LT(MaxAll(u), 4.0f);
  EXPECT_NEAR(Mean(u), 1.0, 0.02);
  EXPECT_NEAR(Variance(u), 36.0 / 12, 0.03);

  Generator a(7), b(7);
  EXPECT_TRUE(AllClose(Uniform(Shape{10}, a), Uniform(Shape{10}, b), 0, 0));
}

TEST(SamplingTest, NormalMoments) {
  Generator gen(11);
  Tensor x = Normal(Shape{100000}, gen, 3, 0.5f);
  EXPECT_NEAR(Mean(x), 3.0, 0.01);
  EXPECT_NEAR(Variance(x), 0.25, 0.005);
}

TEST(SamplingTest, PermutationIsUniform) {
  Generator gen(12);
  std::vector<std::int64_t> p = Permutation(100, gen);
  std::vector<std::int64_t> sorted = p;
  std::sort(sorted.begin(), sorted.end());
  for (std::int64_t i = 0; i < 100; ++i) EXPECT_EQ(sorted[i], i);
  EXPECT_TRUE(Permutation(0, gen).empty());

  // All 6 orders of 3 elements appear about equally often (expected 6000 each,
  // standard deviation ~71).
  std::map<std::vector<std::int64_t>, int> counts;
  for (int i = 0; i < 36000; ++i) ++counts[Permutation(3, gen)];
  EXPECT_EQ(counts.size(), 6u);
  for (const auto& [order, count] : counts) EXPECT_NEAR(count, 6000, 400);
}

TEST(NormalDistributionTest, LogProbAndEntropy) {
  NormalDistribution standard(0, 1);
  Tensor lp = standard.LogProb(Tensor::FromValues(Shape{2}, {0, 2}));
  const double half_log_2pi = 0.5 * std::log(2 * std::numbers::pi);
  EXPECT_NEAR(lp.At<float>({0}), -half_log_2pi, 1e-6);
  EXPECT_NEAR(lp.At<float>({1}), -2 - half_log_2pi, 1e-6);
  EXPECT_NEAR(standard.Entropy(), 1.4189385, 1e-6);

  // The density integrates to 1 (midpoint rule over +-8 standard deviations).
  NormalDistribution n(1, 0.5f);
  constexpr int kSteps = 4000;
  Tensor grid = Tensor::Empty(Shape{kSteps});
  const double dx = 8.0 / kSteps;
  for (int i = 0; i < kSteps; ++i) grid.data<float>()[i] = static_cast<float>(-3 + (i + 0.5) * dx);
  EXPECT_NEAR(SumAll(Exp(n.LogProb(grid))) * dx, 1.0, 1e-4);
}

TEST(NormalDistributionTest, KlMatchesClosedFormAndMonteCarlo) {
  NormalDistribution p(0, 1), q(1, 2);
  EXPECT_FLOAT_EQ(KlDivergence(p, p), 0);
  EXPECT_NEAR(KlDivergence(p, q), std::log(2.0) + 2.0 / 8 - 0.5, 1e-6);
  EXPECT_GT(KlDivergence(q, p), 0);
  EXPECT_NE(KlDivergence(p, q), KlDivergence(q, p));

  Generator gen(13);
  Tensor x = p.Sample(Shape{200000}, gen);
  EXPECT_NEAR(Mean(Sub(p.LogProb(x), q.LogProb(x))), KlDivergence(p, q), 0.01);
}

TEST(NormalDistributionTest, NonPositiveStddevDies) {
  EXPECT_DEATH(NormalDistribution(0, 0), "stddev > 0");
}

TEST(BernoulliTest, SamplesLogProbEntropy) {
  Bernoulli b(Tensor::FromValues(Shape{4}, {0, 0.25f, 0.5f, 1}));
  Generator gen(14);
  Tensor sum = Tensor::Zeros(Shape{4});
  constexpr int kDraws = 20000;
  for (int i = 0; i < kDraws; ++i) sum = Add(sum, b.Sample(gen));
  EXPECT_FLOAT_EQ(sum.At<float>({0}), 0);
  EXPECT_NEAR(sum.At<float>({1}) / kDraws, 0.25, 0.01);
  EXPECT_NEAR(sum.At<float>({2}) / kDraws, 0.5, 0.01);
  EXPECT_FLOAT_EQ(sum.At<float>({3}), kDraws);

  Tensor lp = b.LogProb(Tensor::FromValues(Shape{4}, {0, 1, 0, 1}));
  EXPECT_FLOAT_EQ(lp.At<float>({0}), 0);
  EXPECT_FLOAT_EQ(lp.At<float>({1}), std::log(0.25f));
  EXPECT_FLOAT_EQ(lp.At<float>({2}), std::log(0.5f));
  EXPECT_FLOAT_EQ(lp.At<float>({3}), 0);
  EXPECT_TRUE(std::isinf(b.LogProb(Tensor::FromValues(Shape{4}, {1, 0, 0, 0})).At<float>({0})));

  Tensor h = b.Entropy();
  EXPECT_FLOAT_EQ(h.At<float>({0}), 0);
  EXPECT_NEAR(h.At<float>({2}), std::log(2.0), 1e-6);
  EXPECT_FLOAT_EQ(h.At<float>({3}), 0);
}

TEST(BernoulliTest, FromLogitsAndKl) {
  Bernoulli p = Bernoulli::FromLogits(Tensor::FromValues(Shape{2}, {0, 100}));
  EXPECT_FLOAT_EQ(p.probs().At<float>({0}), 0.5f);
  EXPECT_FLOAT_EQ(p.probs().At<float>({1}), 1.0f);

  Bernoulli a(Tensor::FromValues(Shape{3}, {0.5f, 0.1f, 0.5f}));
  Bernoulli b(Tensor::FromValues(Shape{3}, {0.5f, 0.4f, 0}));
  Tensor kl = KlDivergence(a, b);
  EXPECT_FLOAT_EQ(kl.At<float>({0}), 0);
  EXPECT_NEAR(kl.At<float>({1}), 0.1 * std::log(0.1 / 0.4) + 0.9 * std::log(0.9 / 0.6), 1e-6);
  EXPECT_TRUE(std::isinf(kl.At<float>({2})));
}

TEST(BernoulliTest, InvalidInputsDie) {
  EXPECT_DEATH(Bernoulli(Tensor::FromValues(Shape{1}, {1.5f})), "out of \\[0, 1\\]");
  Bernoulli b(Tensor::FromValues(Shape{1}, {0.5f}));
  EXPECT_DEATH(b.LogProb(Tensor::FromValues(Shape{1}, {0.5f})), "0 or 1");
}

TEST(CategoricalTest, NormalizesAndSamplesInProportion) {
  Categorical c(Tensor::FromValues(Shape{2, 4}, {1, 2, 0, 1, 0, 0, 5, 0}));
  EXPECT_TRUE(
      AllClose(c.probs(), Tensor::FromValues(Shape{2, 4}, {0.25f, 0.5f, 0, 0.25f, 0, 0, 1, 0})));
  Generator gen(15);
  std::vector<int> counts(4);
  constexpr int kDraws = 20000;
  for (int i = 0; i < kDraws; ++i) {
    Tensor s = c.Sample(gen);
    ASSERT_EQ(s.dtype(), DType::kI32);
    ASSERT_EQ(s.shape(), Shape{2});
    ++counts[s.At<std::int32_t>({0})];
    EXPECT_EQ(s.At<std::int32_t>({1}), 2);
  }
  EXPECT_NEAR(counts[0], kDraws / 4, 300);
  EXPECT_NEAR(counts[1], kDraws / 2, 300);
  EXPECT_EQ(counts[2], 0);
  EXPECT_NEAR(counts[3], kDraws / 4, 300);
}

TEST(CategoricalTest, LogProbEntropyKl) {
  Categorical uniform(Tensor::Full(Shape{8}, 1));
  EXPECT_NEAR(uniform.Entropy().Item(), std::log(8.0), 1e-6);
  std::int32_t three = 3;
  Tensor index =
      Tensor::FromValues<std::int32_t>(Shape{}, std::span<const std::int32_t>(&three, 1));
  EXPECT_NEAR(uniform.LogProb(index).Item(), -std::log(8.0), 1e-6);

  Categorical p(Tensor::FromValues(Shape{3}, {0.5f, 0.5f, 0}));
  Categorical q(Tensor::FromValues(Shape{3}, {0.25f, 0.25f, 0.5f}));
  EXPECT_NEAR(KlDivergence(p, q).Item(), std::log(2.0), 1e-6);
  EXPECT_TRUE(std::isinf(KlDivergence(q, p).Item()));
  EXPECT_FLOAT_EQ(KlDivergence(q, q).Item(), 0);
}

TEST(CategoricalTest, FromLogitsIsSoftmax) {
  Tensor logits = Tensor::FromValues(Shape{2, 3}, {1, 2, 3, -1, 0, 1});
  EXPECT_TRUE(AllClose(Categorical::FromLogits(logits).probs(), Softmax(logits, -1), 1e-6f));
}

TEST(CategoricalTest, InvalidInputsDie) {
  EXPECT_DEATH(Categorical(Tensor::FromValues(Shape{2}, {1, -1})), "negative");
  EXPECT_DEATH(Categorical(Tensor::Zeros(Shape{2})), "sum to zero");
  Categorical c(Tensor::Full(Shape{2}, 1));
  std::int32_t five = 5;
  EXPECT_DEATH(
      c.LogProb(Tensor::FromValues<std::int32_t>(Shape{}, std::span<const std::int32_t>(&five, 1))),
      "out of range");
}

}  // namespace
}  // namespace rml::random

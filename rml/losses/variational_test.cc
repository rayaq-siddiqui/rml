#include "rml/losses/variational.h"

#include <cmath>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/grad_check.h"
#include "rml/autograd/variable.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/losses/reduction.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::losses {
namespace {

float Value(const Variable& v) { return v.value().data<float>()[0]; }

TEST(GaussianKlTest, MatchesTheClosedForm) {
  const Variable mean(Tensor::FromValues(Shape{3}, {0, 1, -2}));
  const Variable log_var(Tensor::FromValues(Shape{3}, {0, 0.5f, -1}));
  const Tensor per = GaussianKlToStandardNormal(mean, log_var, Reduction::kNone).value();
  const std::vector<float> m = {0, 1, -2};
  const std::vector<float> lv = {0, 0.5f, -1};
  float total = 0;
  for (int i = 0; i < 3; ++i) {
    const float expected = 0.5f * (std::exp(lv[i]) + m[i] * m[i] - 1 - lv[i]);
    EXPECT_NEAR(per.data<float>()[i], expected, 1e-6f) << i;
    total += expected;
  }
  EXPECT_FLOAT_EQ(per.data<float>()[0], 0);
  EXPECT_NEAR(Value(GaussianKlToStandardNormal(mean, log_var, Reduction::kSum)), total, 1e-5f);
}

TEST(GaussianKlTest, IsNonNegative) {
  random::Generator gen(4);
  const Variable mean(random::Normal(Shape{64}, gen, 0, 2));
  const Variable log_var(random::Normal(Shape{64}, gen, 0, 2));
  const Tensor per = GaussianKlToStandardNormal(mean, log_var, Reduction::kNone).value();
  for (int i = 0; i < 64; ++i) EXPECT_GE(per.data<float>()[i], 0.0f) << i;
}

TEST(GaussianKlTest, NumericGradients) {
  random::Generator gen(5);
  Variable mean(random::Normal(Shape{2, 3}, gen), /*requires_grad=*/true);
  Variable log_var(random::Normal(Shape{2, 3}, gen, 0, 0.5f), /*requires_grad=*/true);
  const std::vector<Variable> vars = {mean, log_var};
  const Status status = autograd::GradCheckVariables(
      [&] { return GaussianKlToStandardNormal(mean, log_var, Reduction::kSum); }, vars);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(ReparameterizedSampleTest, HasTheRequestedMeanAndVariance) {
  constexpr int kCount = 20000;
  const Variable mean(Tensor::Full(Shape{kCount}, 1.5f));
  const Variable log_var(Tensor::Full(Shape{kCount}, std::log(0.25f)));
  random::Generator gen(6);
  const Tensor z = ReparameterizedSample(mean, log_var, gen).value();
  double sum = 0;
  double sum_sq = 0;
  for (int i = 0; i < kCount; ++i) {
    sum += z.data<float>()[i];
    sum_sq += static_cast<double>(z.data<float>()[i]) * z.data<float>()[i];
  }
  const double sample_mean = sum / kCount;
  EXPECT_NEAR(sample_mean, 1.5, 0.01);
  EXPECT_NEAR(sum_sq / kCount - sample_mean * sample_mean, 0.25, 0.01);
}

TEST(ReparameterizedSampleTest, NumericGradientsWithAFixedNoiseDraw) {
  random::Generator init(7);
  Variable mean(random::Normal(Shape{2, 3}, init), /*requires_grad=*/true);
  Variable log_var(random::Normal(Shape{2, 3}, init, 0, 0.5f), /*requires_grad=*/true);
  const std::vector<Variable> vars = {mean, log_var};
  const Status status = autograd::GradCheckVariables(
      [&] {
        random::Generator gen(8);
        return ReparameterizedSample(mean, log_var, gen);
      },
      vars);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(VariationalDeathTest, RejectsMismatchedShapes) {
  const Variable mean(Tensor::Zeros(Shape{2, 3}));
  const Variable log_var(Tensor::Zeros(Shape{3, 2}));
  random::Generator gen(9);
  EXPECT_DEATH(GaussianKlToStandardNormal(mean, log_var), "differ in shape");
  EXPECT_DEATH(ReparameterizedSample(mean, log_var, gen), "differ in shape");
}

}  // namespace
}  // namespace rml::losses

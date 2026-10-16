#include "rml/optim/optimizer.h"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/optim/adam.h"
#include "rml/optim/rmsprop.h"
#include "rml/optim/sgd.h"

namespace rml::optim {
namespace {

using autograd::Variable;

Variable Param(std::vector<float> values) {
  const auto n = static_cast<std::int64_t>(values.size());
  return Variable(Tensor::FromValues<float>({n}, values), /*requires_grad=*/true);
}

void SetGrad(Variable& p, std::vector<float> values) {
  const auto n = static_cast<std::int64_t>(values.size());
  p.set_grad(Tensor::FromValues<float>({n}, values));
}

float At(const Variable& p, std::int64_t i) { return p.value().data<float>()[i]; }

TEST(SgdTest, PlainStepFollowsTheGradient) {
  Variable p = Param({1, -2});
  Sgd sgd({p}, {.lr = 0.1f});
  SetGrad(p, {2, -4});
  sgd.Step();
  EXPECT_FLOAT_EQ(At(p, 0), 0.8f);
  EXPECT_FLOAT_EQ(At(p, 1), -1.6f);
  EXPECT_EQ(sgd.step_count(), 1);
}

TEST(SgdTest, MomentumAccumulatesVelocity) {
  Variable p = Param({0});
  Sgd sgd({p}, {.lr = 0.1f, .momentum = 0.9f});
  SetGrad(p, {1});
  sgd.Step();  // buf = 1
  sgd.Step();  // buf = 1.9
  EXPECT_NEAR(At(p, 0), -0.1f * (1 + 1.9f), 1e-6);
}

TEST(SgdTest, NesterovLooksAhead) {
  Variable p = Param({0});
  Sgd sgd({p}, {.lr = 0.1f, .momentum = 0.9f, .nesterov = true});
  SetGrad(p, {1});
  sgd.Step();  // 1 + 0.9 * 1
  sgd.Step();  // 1 + 0.9 * 1.9
  EXPECT_NEAR(At(p, 0), -0.1f * (1.9f + 2.71f), 1e-6);
}

TEST(SgdTest, WeightDecayAddsToTheGradient) {
  Variable p = Param({2});
  Sgd sgd({p}, {.lr = 0.1f, .weight_decay = 0.5f});
  SetGrad(p, {0});
  sgd.Step();
  EXPECT_FLOAT_EQ(At(p, 0), 2 - 0.1f * 0.5f * 2);
}

TEST(SgdDeathTest, NesterovNeedsMomentum) {
  EXPECT_DEATH(Sgd({Param({0})}, {.nesterov = true}), "Nesterov");
}

TEST(RmsPropTest, FirstStepIsScaledByTheRunningRms) {
  Variable p = Param({0, 0});
  RmsProp rms({p}, {.lr = 0.01f, .alpha = 0.99f});
  SetGrad(p, {3, -0.5f});
  rms.Step();
  // v = 0.01 g^2, so g / sqrt(v) = 10 sign(g).
  EXPECT_NEAR(At(p, 0), -0.1f, 1e-5);
  EXPECT_NEAR(At(p, 1), 0.1f, 1e-5);
}

TEST(AdamTest, FirstStepHasMagnitudeLr) {
  Variable p = Param({1, 1});
  Adam adam({p}, {.lr = 0.01f});
  SetGrad(p, {100, -0.001f});
  adam.Step();
  // Bias correction makes m / sqrt(v) = sign(g) on the first step, whatever |g|.
  EXPECT_NEAR(At(p, 0), 0.99f, 1e-5);
  EXPECT_NEAR(At(p, 1), 1.01f, 1e-4);
}

TEST(AdamTest, MatchesReferenceLoop) {
  Variable p = Param({0.5f});
  Adam adam({p}, {.lr = 0.1f, .weight_decay = 0.1f});
  double ref = 0.5, m = 0, v = 0;
  for (int t = 1; t <= 5; ++t) {
    const float g = 0.3f * static_cast<float>(t);
    SetGrad(p, {g});
    adam.Step();
    const double gd = g + 0.1 * ref;
    m = 0.9 * m + 0.1 * gd;
    v = 0.999 * v + 0.001 * gd * gd;
    ref -= 0.1 * (m / (1 - std::pow(0.9, t))) / (std::sqrt(v / (1 - std::pow(0.999, t))) + 1e-8);
    EXPECT_NEAR(At(p, 0), ref, 1e-5) << "step " << t;
  }
}

TEST(AdamWTest, DecayIsDecoupledFromTheGradient) {
  Variable p = Param({1});
  AdamW adamw({p}, {.lr = 0.1f, .weight_decay = 0.1f});
  SetGrad(p, {0.5f});
  adamw.Step();
  // p *= 1 - lr * wd, then the Adam step of size lr.
  EXPECT_NEAR(At(p, 0), 0.99f - 0.1f, 1e-6);
}

TEST(OptimizerTest, SkipsParametersWithoutGradients) {
  Variable used = Param({1});
  Variable unused = Param({1});
  Adam adam({used, unused}, {.lr = 0.1f});
  SetGrad(used, {1});
  adam.Step();
  EXPECT_NE(At(used, 0), 1.0f);
  EXPECT_EQ(At(unused, 0), 1.0f);
}

TEST(OptimizerTest, ZeroGradClearsGradients) {
  Variable p = Param({1});
  Sgd sgd({p});
  SetGrad(p, {1});
  sgd.ZeroGrad();
  EXPECT_FALSE(p.grad().defined() && p.grad().data<float>()[0] != 0);
}

// Minimizes ||p - target||^2 by autograd and returns the final distance.
template <typename Opt, typename Options>
float MinimizeQuadratic(Options options, int steps) {
  Variable p = Param({5, -3, 1});
  const Variable target(Tensor::FromValues({3}, {1, 2, -1}));
  Opt opt({p}, options);
  for (int i = 0; i < steps; ++i) {
    opt.ZeroGrad();
    autograd::SumAll(autograd::Square(autograd::Sub(p, target))).Backward();
    opt.Step();
  }
  return std::sqrt(autograd::SumAll(autograd::Square(autograd::Sub(p, target))).value().Item());
}

TEST(OptimizerTest, EveryOptimizerConvergesOnAQuadratic) {
  EXPECT_LT(MinimizeQuadratic<Sgd>(SgdOptions{.lr = 0.1f}, 100), 1e-3f);
  EXPECT_LT(MinimizeQuadratic<Sgd>(SgdOptions{.lr = 0.05f, .momentum = 0.9f}, 300), 1e-3f);
  EXPECT_LT(
      MinimizeQuadratic<Sgd>(SgdOptions{.lr = 0.05f, .momentum = 0.9f, .nesterov = true}, 300),
      1e-3f);
  EXPECT_LT(MinimizeQuadratic<RmsProp>(RmsPropOptions{.lr = 0.01f}, 1000), 2e-2f);
  EXPECT_LT(MinimizeQuadratic<Adam>(AdamOptions{.lr = 0.1f}, 500), 1e-2f);
  EXPECT_LT(MinimizeQuadratic<AdamW>(AdamWOptions{.lr = 0.1f, .weight_decay = 0}, 500), 1e-2f);
}

TEST(OptimizerTest, StateRoundTripsThroughNamedState) {
  Variable a = Param({1, 2});
  Variable b = Param({-1, 0, 3});
  Adam first({a, b}, {.lr = 0.1f});
  for (int i = 0; i < 3; ++i) {
    SetGrad(a, {0.5f, -1});
    SetGrad(b, {1, 2, -3});
    first.Step();
  }
  const std::vector<std::pair<std::string, Tensor>> state = first.NamedState();
  EXPECT_EQ(state.size(), 5u);  // step + 2 slots x 2 params

  Variable a2(a.value().Clone(), true);
  Variable b2(b.value().Clone(), true);
  Adam second({a2, b2}, {.lr = 0.1f});
  ASSERT_TRUE(second.LoadState(state).ok());
  EXPECT_EQ(second.step_count(), 3);

  SetGrad(a, {0.2f, 0.2f});
  SetGrad(b, {0.2f, 0.2f, 0.2f});
  SetGrad(a2, {0.2f, 0.2f});
  SetGrad(b2, {0.2f, 0.2f, 0.2f});
  first.Step();
  second.Step();
  for (int i = 0; i < 2; ++i) EXPECT_EQ(At(a, i), At(a2, i));
  for (int i = 0; i < 3; ++i) EXPECT_EQ(At(b, i), At(b2, i));
}

TEST(OptimizerTest, LoadStateRejectsMismatches) {
  Variable p = Param({1, 2});
  Adam adam({p});
  const std::vector<std::pair<std::string, Tensor>> bad_name = {{"nope.0", Tensor::Zeros({2})}};
  EXPECT_FALSE(adam.LoadState(bad_name).ok());
  const std::vector<std::pair<std::string, Tensor>> bad_shape = {{"exp_avg.0", Tensor::Zeros({3})}};
  EXPECT_FALSE(adam.LoadState(bad_shape).ok());
  const std::vector<std::pair<std::string, Tensor>> bad_index = {{"exp_avg.7", Tensor::Zeros({2})}};
  EXPECT_FALSE(adam.LoadState(bad_index).ok());
}

TEST(OptimizerDeathTest, RejectsParametersWithoutRequiresGrad) {
  EXPECT_DEATH(Sgd({Variable(Tensor::Zeros({2}))}), "requires_grad");
}

}  // namespace
}  // namespace rml::optim

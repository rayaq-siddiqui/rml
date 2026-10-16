#include "rml/optim/clip.h"

#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"

namespace rml::optim {
namespace {

using autograd::Variable;

Variable WithGrad(std::vector<float> grad) {
  const auto n = static_cast<std::int64_t>(grad.size());
  Variable p(Tensor::Zeros({n}), /*requires_grad=*/true);
  p.set_grad(Tensor::FromValues<float>({n}, grad));
  return p;
}

TEST(ClipGradNormTest, ScalesAllGradientsTogether) {
  const std::vector<Variable> params = {WithGrad({3}), WithGrad({0, 4})};
  EXPECT_FLOAT_EQ(ClipGradNorm(params, 1), 5);
  EXPECT_NEAR(params[0].grad().data<float>()[0], 0.6f, 1e-6);
  EXPECT_NEAR(params[1].grad().data<float>()[1], 0.8f, 1e-6);
}

TEST(ClipGradNormTest, LeavesSmallGradientsAlone) {
  const std::vector<Variable> params = {WithGrad({0.3f, 0.4f})};
  EXPECT_FLOAT_EQ(ClipGradNorm(params, 1), 0.5f);
  EXPECT_FLOAT_EQ(params[0].grad().data<float>()[0], 0.3f);
}

TEST(ClipGradNormTest, IgnoresParametersWithoutGradients) {
  const std::vector<Variable> params = {Variable(Tensor::Zeros({2}), true), WithGrad({6, 8})};
  EXPECT_FLOAT_EQ(ClipGradNorm(params, 5), 10);
  EXPECT_FALSE(params[0].grad().defined());
  EXPECT_NEAR(params[1].grad().data<float>()[0], 3, 1e-5);
}

TEST(ClipGradValueTest, ClampsEachElement) {
  const std::vector<Variable> params = {WithGrad({-3, 0.5f, 2})};
  ClipGradValue(params, 1);
  const float* g = params[0].grad().data<float>();
  EXPECT_EQ(g[0], -1);
  EXPECT_EQ(g[1], 0.5f);
  EXPECT_EQ(g[2], 1);
}

}  // namespace
}  // namespace rml::optim

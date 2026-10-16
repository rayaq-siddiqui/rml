#include "rml/losses/contrastive.h"

#include <cmath>
#include <span>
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

TEST(ContrastiveLossTest, PullsSimilarAndPushesDissimilarWithinTheMargin) {
  // Pair distances 3, 0.5 and 5.
  Variable a(Tensor::FromValues(Shape{3, 2}, {0, 0, 0, 0, 0, 0}));
  Variable b(Tensor::FromValues(Shape{3, 2}, {3, 0, 0.3f, 0.4f, 3, 4}));
  Tensor per =
      ContrastiveLoss(a, b, Tensor::FromValues(Shape{3}, {1, 0, 0}), 2, Reduction::kNone).value();
  EXPECT_NEAR(per.data<float>()[0], 9, 1e-5);
  EXPECT_NEAR(per.data<float>()[1], 1.5 * 1.5, 1e-5);
  EXPECT_NEAR(per.data<float>()[2], 0, 1e-7);
}

TEST(ContrastiveLossTest, Gradients) {
  random::Generator gen(1);
  const Tensor same = Tensor::FromValues(Shape{4}, {1, 0, 0, 1});
  Status status = autograd::GradCheck(
      [&](std::span<const Variable> in) { return ContrastiveLoss(in[0], in[1], same, 3); },
      std::vector<Tensor>{random::Normal(Shape{4, 3}, gen), random::Normal(Shape{4, 3}, gen)});
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(InfoNceLossTest, AlignedPairsCostLessThanShuffledOnes) {
  random::Generator gen(2);
  Tensor x = random::Normal(Shape{8, 16}, gen);
  const float aligned = Value(InfoNceLoss(Variable(x), Variable(x)));
  Tensor rolled = Tensor::Empty(x.shape());
  for (int i = 0; i < 8; ++i) {
    for (int d = 0; d < 16; ++d)
      rolled.data<float>()[i * 16 + d] = x.data<float>()[((i + 1) % 8) * 16 + d];
  }
  const float shuffled = Value(InfoNceLoss(Variable(x), Variable(rolled)));
  EXPECT_LT(aligned, 0.1f);
  EXPECT_GT(shuffled, std::log(8.0f));
}

TEST(InfoNceLossTest, Gradients) {
  random::Generator gen(3);
  Status status = autograd::GradCheck(
      [](std::span<const Variable> in) { return InfoNceLoss(in[0], in[1], 0.5f); },
      std::vector<Tensor>{random::Normal(Shape{4, 3}, gen), random::Normal(Shape{4, 3}, gen)});
  EXPECT_TRUE(status.ok()) << status.message();
}

}  // namespace
}  // namespace rml::losses

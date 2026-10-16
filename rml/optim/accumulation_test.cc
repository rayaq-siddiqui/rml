#include "rml/optim/accumulation.h"

#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"
#include "rml/optim/sgd.h"

namespace rml::optim {
namespace {

using autograd::Variable;

// Mean squared error of y = w * x over rows [start, end) of a fixed batch.
Variable Loss(const Variable& w, std::int64_t start, std::int64_t end) {
  const Tensor x = Tensor::FromValues({4}, {1, 2, 3, 4});
  const Tensor y = Tensor::FromValues({4}, {2, 3, 7, 9});
  const Variable xs(x.Slice(0, start, end).Contiguous());
  const Variable ys(y.Slice(0, start, end).Contiguous());
  return autograd::MeanAll(autograd::Square(autograd::Sub(autograd::Mul(w, xs), ys)));
}

TEST(GradientAccumulatorTest, MicroBatchesMatchTheFullBatch) {
  Variable full(Tensor::FromValues({1}, {0.5f}), true);
  Sgd full_sgd({full}, {.lr = 0.01f});
  Loss(full, 0, 4).Backward();
  full_sgd.Step();

  Variable micro(Tensor::FromValues({1}, {0.5f}), true);
  Sgd micro_sgd({micro}, {.lr = 0.01f});
  GradientAccumulator acc(micro_sgd, 2);
  autograd::Mul(Loss(micro, 0, 2), acc.loss_scale()).Backward();
  EXPECT_FALSE(acc.Step());
  EXPECT_EQ(micro.value().Item(), 0.5f);
  autograd::Mul(Loss(micro, 2, 4), acc.loss_scale()).Backward();
  EXPECT_TRUE(acc.Step());

  EXPECT_NEAR(micro.value().Item(), full.value().Item(), 1e-6);
  EXPECT_EQ(micro_sgd.step_count(), 1);
  EXPECT_FALSE(micro.grad().defined() && micro.grad().Item() != 0);
}

}  // namespace
}  // namespace rml::optim

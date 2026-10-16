#include "rml/nn/embedding.h"

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/autograd/grad_check.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::nn {
namespace {

Tensor Ids(const Shape& shape, std::vector<std::int32_t> ids) {
  return Tensor::FromValues<std::int32_t>(shape, ids);
}

TEST(EmbeddingTest, LooksUpRows) {
  random::Generator gen(0);
  Embedding emb(5, 3, gen);
  Variable out = emb(Ids(Shape{2, 2}, {4, 0, 4, 2}));
  ASSERT_EQ(out.shape(), (Shape{2, 2, 3}));
  const Tensor& w = emb.weight().value();
  for (std::int64_t d = 0; d < 3; ++d) {
    EXPECT_EQ(out.value().At<float>({0, 0, d}), w.At<float>({4, d}));
    EXPECT_EQ(out.value().At<float>({1, 1, d}), w.At<float>({2, d}));
  }
}

TEST(EmbeddingTest, GradientAccumulatesOnRepeatedIds) {
  random::Generator gen(0);
  Embedding emb(4, 2, gen);
  autograd::SumAll(emb(Ids(Shape{3}, {1, 3, 1}))).Backward();
  Tensor expected = Tensor::FromValues(Shape{4, 2}, {0, 0, 2, 2, 0, 0, 1, 1});
  EXPECT_TRUE(AllClose(emb.weight().grad(), expected, 0, 0));
}

TEST(EmbeddingTest, NumericGradient) {
  random::Generator gen(1);
  Embedding emb(4, 3, gen);
  Tensor ids = Ids(Shape{2, 3}, {0, 3, 3, 1, 0, 0});
  std::vector<Variable> vars = emb.Parameters();
  Status status = autograd::GradCheckVariables([&] { return autograd::Tanh(emb(ids)); }, vars);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(EmbeddingDeathTest, IdOutOfRange) {
  random::Generator gen(0);
  Embedding emb(4, 2, gen);
  EXPECT_DEATH(emb(Ids(Shape{1}, {4})), "out of range");
}

}  // namespace
}  // namespace rml::nn

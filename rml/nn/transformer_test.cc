#include "rml/nn/transformer.h"

#include <string>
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

TEST(TransformerBlockTest, ParametersAreNamedBySublayer) {
  random::Generator gen(1);
  TransformerBlock block(8, 2, gen);
  std::vector<std::string> names;
  for (const auto& [name, p] : block.NamedParameters()) names.push_back(name);
  const std::vector<std::string> expected = {"ln1.weight",    "ln1.bias",        "attn.qkv.weight",
                                             "attn.qkv.bias", "attn.out.weight", "attn.out.bias",
                                             "ln2.weight",    "ln2.bias",        "fc.weight",
                                             "fc.bias",       "proj.weight",     "proj.bias"};
  EXPECT_EQ(names, expected);
  // Two norms, attention (4d^2 + 4d), and the MLP (8d^2 + 5d).
  EXPECT_EQ(block.NumParameters(), 4 * 8 + (4 * 64 + 4 * 8) + (8 * 64 + 5 * 8));
}

TEST(TransformerBlockTest, KeepsShapeAndCausality) {
  random::Generator gen(2);
  TransformerBlock block(8, 2, gen);
  Tensor x = random::Normal(Shape{2, 5, 8}, gen);
  Tensor changed = x.Clone();
  for (int i = 4 * 8; i < 5 * 8; ++i) changed.data<float>()[i] -= 2;
  Tensor a = block(Variable(x)).value();
  Tensor b = block(Variable(changed)).value();
  ASSERT_EQ(a.shape(), (Shape{2, 5, 8}));
  EXPECT_TRUE(AllClose(a.Slice(1, 0, 4).Contiguous(), b.Slice(1, 0, 4).Contiguous(), 0, 1e-5f));
}

TEST(TransformerBlockTest, GradientsOfInputAndParameters) {
  random::Generator gen(3);
  TransformerBlock block(4, 2, gen, {.mlp_ratio = 2});
  Variable x(random::Normal(Shape{2, 3, 4}, gen), /*requires_grad=*/true);
  std::vector<Variable> vars = block.Parameters();
  vars.push_back(x);
  Status status = autograd::GradCheckVariables([&] { return block(x); }, vars);
  EXPECT_TRUE(status.ok()) << status.message();
}

}  // namespace
}  // namespace rml::nn

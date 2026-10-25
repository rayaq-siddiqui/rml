#include "examples/tiny_net/tiny_net.h"

#include <array>
#include <cstdint>
#include <string>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"

namespace rml::tiny_net {
namespace {

// The exact output for DummyInput(), printed by tools/make_tiny_net.py.
constexpr std::array<float, kBatch * kDimOut> kExpected = {-0.234375f, -0.015625f, -0.109375f,
                                                           -0.234375f, 1.796875f,  -0.15625f};

void ExpectExact(const Tensor& y) {
  ASSERT_EQ(y.shape(), (Shape{kBatch, kDimOut}));
  for (std::int64_t i = 0; i < y.numel(); ++i) {
    EXPECT_EQ(y.data<float>()[i], kExpected[i]) << "element " << i;
  }
}

TEST(TinyNetTest, DummyValuesAreNonZero) {
  Weights w = DummyWeights();
  for (const Tensor* t : {&w.w1, &w.b1, &w.w2, &w.b2}) {
    for (std::int64_t i = 0; i < t->numel(); ++i) EXPECT_NE(t->data<float>()[i], 0.0f);
  }
  Tensor x = DummyInput();
  for (std::int64_t i = 0; i < x.numel(); ++i) EXPECT_NE(x.data<float>()[i], 0.0f);
}

TEST(TinyNetTest, ReferenceIsExact) { ExpectExact(ReferenceForward(DummyWeights(), DummyInput())); }

struct Case {
  std::string framework;
  bool fuse;
};

class TinyNetGraphTest : public testing::TestWithParam<Case> {};

TEST_P(TinyNetGraphTest, MatchesTheExactOutput) {
  const Case& c = GetParam();
  auto executor = Load("examples/tiny_net/testdata/" + c.framework + "_tiny_net", {.fuse = c.fuse});
  ASSERT_TRUE(executor.has_value()) << executor.status().message();
  auto y = Infer(*executor, DummyInput());
  ASSERT_TRUE(y.has_value()) << y.status().message();
  ExpectExact(*y);
}

INSTANTIATE_TEST_SUITE_P(Frameworks, TinyNetGraphTest,
                         testing::Values(Case{"torch", true}, Case{"torch", false},
                                         Case{"jax", true}, Case{"jax", false}, Case{"tf", true},
                                         Case{"tf", false}),
                         [](const testing::TestParamInfo<Case>& param_info) {
                           return param_info.param.framework +
                                  (param_info.param.fuse ? "_fused" : "_unfused");
                         });

}  // namespace
}  // namespace rml::tiny_net

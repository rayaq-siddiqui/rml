#include "examples/tiny_models/tiny_models.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <tuple>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"

namespace rml::tiny_models {
namespace {

TEST(TinyModelsTest, DummyInputsAreNonZero) {
  for (Model model : kModels) {
    Tensor x = DummyInput(model);
    ASSERT_GT(x.numel(), 0) << Name(model);
    for (std::int64_t i = 0; i < x.numel(); ++i) {
      EXPECT_NE(x.data<float>()[i], 0.0f) << Name(model) << " element " << i;
    }
  }
}

TEST(TinyModelsTest, ExpectedOutputsMatchTheirShapes) {
  for (Model model : kModels) {
    EXPECT_EQ(static_cast<std::int64_t>(ExpectedOutput(model).size()),
              OutputShape(model).NumElements())
        << Name(model);
  }
}

class TinyModelsGraphTest
    : public testing::TestWithParam<std::tuple<Model, std::string_view, bool>> {};

TEST_P(TinyModelsGraphTest, MatchesTheExactOutput) {
  const auto [model, framework, fuse] = GetParam();
  const std::string stem =
      "examples/tiny_models/testdata/" + std::string(framework) + "_" + std::string(Name(model));
  auto executor = Load(stem, {.fuse = fuse});
  ASSERT_TRUE(executor.has_value()) << executor.status().message();
  auto y = Infer(*executor, DummyInput(model), OutputShape(model));
  ASSERT_TRUE(y.has_value()) << y.status().message();
  std::span<const float> want = ExpectedOutput(model);
  for (std::int64_t i = 0; i < y->numel(); ++i) {
    EXPECT_EQ(y->data<float>()[i], want[i]) << "element " << i;
  }
}

INSTANTIATE_TEST_SUITE_P(
    ModelsAndFrameworks, TinyModelsGraphTest,
    testing::Combine(testing::ValuesIn(kModels), testing::ValuesIn(kFrameworks), testing::Bool()),
    [](const testing::TestParamInfo<TinyModelsGraphTest::ParamType>& param_info) {
      return std::string(std::get<1>(param_info.param)) + "_" +
             std::string(Name(std::get<0>(param_info.param))) +
             (std::get<2>(param_info.param) ? "_fused" : "_unfused");
    });

}  // namespace
}  // namespace rml::tiny_models

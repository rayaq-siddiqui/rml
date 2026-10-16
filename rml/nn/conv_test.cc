#include "rml/nn/conv.h"

#include <cstddef>
#include <cstdint>
#include <span>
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

// The definition: out[n, o, oy, ox] = b[o] + sum over c, i, j of
// w[o, c, i, j] x[n, c, oy s + i - p, ox s + j - p], zero outside the image.
Tensor ReferenceConv(const Tensor& x, const Tensor& w, const Tensor& b, std::int64_t stride,
                     std::int64_t padding) {
  const std::int64_t n = x.dim(0), c = x.dim(1), h = x.dim(2), wd = x.dim(3);
  const std::int64_t o = w.dim(0), k = w.dim(2);
  const std::int64_t oh = (h + 2 * padding - k) / stride + 1;
  const std::int64_t ow = (wd + 2 * padding - k) / stride + 1;
  Tensor out = Tensor::Zeros(Shape{n, o, oh, ow});
  for (std::int64_t b0 = 0; b0 < n; ++b0) {
    for (std::int64_t f = 0; f < o; ++f) {
      for (std::int64_t oy = 0; oy < oh; ++oy) {
        for (std::int64_t ox = 0; ox < ow; ++ox) {
          float sum = b.defined() ? b.At<float>({f}) : 0.0f;
          for (std::int64_t ch = 0; ch < c; ++ch) {
            for (std::int64_t i = 0; i < k; ++i) {
              for (std::int64_t j = 0; j < k; ++j) {
                const std::int64_t y = oy * stride + i - padding;
                const std::int64_t xx = ox * stride + j - padding;
                if (y < 0 || y >= h || xx < 0 || xx >= wd) continue;
                sum += w.At<float>({f, ch, i, j}) * x.At<float>({b0, ch, y, xx});
              }
            }
          }
          out.data<float>()[((b0 * o + f) * oh + oy) * ow + ox] = sum;
        }
      }
    }
  }
  return out;
}

struct ConvCase {
  std::int64_t kernel, stride, padding;
};

class ConvTest : public testing::TestWithParam<ConvCase> {};

TEST_P(ConvTest, MatchesTheDefinition) {
  const auto [kernel, stride, padding] = GetParam();
  random::Generator gen(7);
  Conv2d conv(3, 4, kernel, gen, {.stride = stride, .padding = padding});
  const Tensor x = random::Normal(Shape{2, 3, 7, 6}, gen);
  const Tensor expected =
      ReferenceConv(x, conv.weight().value(), conv.bias().value(), stride, padding);
  const Tensor y = conv(Variable(x)).value();
  ASSERT_EQ(y.shape(), expected.shape());
  EXPECT_TRUE(AllClose(y, expected, /*rtol=*/1e-5f, /*atol=*/1e-5f));
}

TEST_P(ConvTest, GradientsOfInputAndParameters) {
  const auto [kernel, stride, padding] = GetParam();
  random::Generator gen(8);
  Conv2d conv(2, 3, kernel, gen, {.stride = stride, .padding = padding});
  Variable x(random::Normal(Shape{2, 2, 5, 6}, gen), /*requires_grad=*/true);
  std::vector<Variable> vars = conv.Parameters();
  vars.push_back(x);
  const Status status = autograd::GradCheckVariables([&] { return conv(x); }, vars);
  EXPECT_TRUE(status.ok()) << status.message();
}

INSTANTIATE_TEST_SUITE_P(Geometries, ConvTest,
                         testing::Values(ConvCase{1, 1, 0}, ConvCase{3, 1, 0}, ConvCase{3, 1, 1},
                                         ConvCase{3, 2, 1}, ConvCase{2, 2, 0}, ConvCase{5, 1, 2}));

TEST(UnfoldTest, CopiesEachPatchIntoAColumn) {
  // One 3 x 3 channel holding 0..8, 2 x 2 patches.
  const Tensor x = Tensor::Arange(9).Reshape({1, 1, 3, 3});
  const Tensor cols = Unfold(Variable(x), 2).value();
  ASSERT_EQ(cols.shape(), (Shape{1, 4, 4}));
  const std::vector<float> expected = {0, 1, 3, 4, 1, 2, 4, 5, 3, 4, 6, 7, 4, 5, 7, 8};
  EXPECT_TRUE(AllClose(cols, Tensor::FromValues<float>(Shape{1, 4, 4}, expected), 0.0f));
}

TEST(UnfoldTest, GradientAddsOverlappingPatches) {
  random::Generator gen(9);
  const Status status =
      autograd::GradCheck([](std::span<const Variable> in) { return Unfold(in[0], 3, 2, 1); },
                          std::vector<Tensor>{random::Normal(Shape{2, 2, 5, 4}, gen)});
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST(MaxPoolTest, TakesTheWindowMaximum) {
  const Tensor x = Tensor::FromValues(Shape{1, 1, 4, 4}, {1, 5, 2, 0,  //
                                                          3, 4, 8, 1,  //
                                                          0, 0, 2, 2,  //
                                                          9, 1, 3, 7});
  MaxPool2d pool(2);
  EXPECT_TRUE(AllClose(pool(Variable(x)).value(),
                       Tensor::FromValues(Shape{1, 1, 2, 2}, {5, 8, 9, 7}), 0.0f));
}

TEST(MaxPoolTest, GradientGoesToTheMaximum) {
  // A permutation keeps every window's maximum unique, so central
  // differences never cross a tie.
  constexpr int kSize = 2 * 3 * 6 * 5;
  std::vector<float> values(kSize);
  for (int i = 0; i < kSize; ++i) {
    values[static_cast<std::size_t>(i)] = 0.1f * static_cast<float>(i * 37 % kSize);
  }
  const Tensor x = Tensor::FromValues<float>(Shape{2, 3, 6, 5}, values);
  const Status status = autograd::GradCheck(
      [](std::span<const Variable> in) { return MaxPool2dFunctional(in[0], 2); },
      std::vector<Tensor>{x});
  EXPECT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(MaxPool2dFunctional(Variable(x), 3, 1).shape(), (Shape{2, 3, 4, 3}));
}

TEST(FlattenTest, KeepsTheBatchAxis) {
  Flatten flatten;
  EXPECT_EQ(flatten(Variable(Tensor::Zeros(Shape{2, 3, 4, 5}))).shape(), (Shape{2, 60}));
}

TEST(ConvDeathTest, RejectsBadShapes) {
  random::Generator gen(0);
  Conv2d conv(3, 4, 3, gen);
  EXPECT_DEATH(conv(Variable(Tensor::Zeros(Shape{1, 2, 5, 5}))), "Conv2d expects");
  EXPECT_DEATH(conv(Variable(Tensor::Zeros(Shape{1, 3, 2, 5}))), "larger than");
  EXPECT_DEATH(MaxPool2dFunctional(Variable(Tensor::Zeros(Shape{3, 4})), 2), "N, C, H, W");
}

}  // namespace
}  // namespace rml::nn

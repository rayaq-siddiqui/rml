#include "rml/graph/winograd.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/thread_pool.h"
#include "rml/linalg/gemm.h"

namespace rml::graph::kernels {
namespace {

using linalg::internal::GemmKernel;

std::vector<float> Uniform(std::int64_t n, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(static_cast<std::size_t>(n));
  for (float& x : v) x = dist(rng);
  return v;
}

struct Case {
  std::int64_t n, in, out, h, w, pad;
  int threads;
};

std::vector<float> DirectConv(const Case& c, const std::vector<float>& x,
                              const std::vector<float>& f, const std::vector<float>& bias) {
  std::vector<float> y;
  const std::int64_t oh = c.h + 2 * c.pad - 2, ow = c.w + 2 * c.pad - 2;
  for (std::int64_t b = 0; b < c.n; ++b) {
    for (std::int64_t o = 0; o < c.out; ++o) {
      for (std::int64_t p = 0; p < oh * ow; ++p) {
        double sum = bias[static_cast<std::size_t>(o)];
        for (std::int64_t t = 0; t < c.in * 9; ++t) {
          const std::int64_t row = p / ow + t % 9 / 3 - c.pad, column = p % ow + t % 3 - c.pad;
          if (row < 0 || row >= c.h || column < 0 || column >= c.w) continue;
          sum += static_cast<double>(f[static_cast<std::size_t>(o * c.in * 9 + t)]) *
                 x[static_cast<std::size_t>(((b * c.in + t / 9) * c.h + row) * c.w + column)];
        }
        y.push_back(static_cast<float>(sum));
      }
    }
  }
  return y;
}

class WinogradTest : public testing::TestWithParam<Case> {};

TEST_P(WinogradTest, MatchesTheDirectSumForEveryKernel) {
  const Case& c = GetParam();
  std::mt19937 rng(91);
  const std::vector<float> x = Uniform(c.n * c.in * c.h * c.w, rng);
  const std::vector<float> f = Uniform(c.out * c.in * 9, rng);
  const std::vector<float> bias = Uniform(c.out, rng);
  const std::vector<float> want = DirectConv(c, x, f, bias);
  // The products' sum has a spread of sqrt(9 in) / 3. Against it a float32
  // direct sum is off by up to about 1e-5 (5e-7 RMS), and the transforms cost a
  // factor of 4 to 6.
  const float spread = std::sqrt(static_cast<float>(9 * c.in)) / 3.0f;
  const float tolerance = 6e-5f * spread;
  ThreadPool pool(c.threads);
  for (const GemmKernel kernel : {GemmKernel::kPortable, GemmKernel::kAvx2, GemmKernel::kAvx512}) {
    if (!linalg::internal::GemmKernelSupported(kernel)) continue;
    const WinogradFilters filters(f.data(), c.out, c.in, kernel);
    std::vector<float> got(want.size(), 99.0f);
    WinogradConv2d(filters, x.data(), c.n, c.h, c.w, c.pad, bias.data(), got.data(), pool);
    double squares = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      ASSERT_NEAR(got[i], want[i], tolerance) << "at " << i;
      squares += std::pow(static_cast<double>(got[i]) - want[i], 2);
    }
    EXPECT_LE(std::sqrt(squares / static_cast<double>(want.size())), 6e-6 * spread);
    WinogradConv2d(filters, x.data(), c.n, c.h, c.w, c.pad, nullptr, got.data(), pool);
    ASSERT_NEAR(got[0], want[0] - bias[0], tolerance);
  }
}

INSTANTIATE_TEST_SUITE_P(Shapes, WinogradTest,
                         testing::Values(Case{1, 1, 1, 3, 3, 0, 1}, Case{1, 1, 1, 1, 1, 1, 1},
                                         Case{2, 3, 5, 9, 14, 0, 1}, Case{1, 16, 20, 32, 32, 1, 4},
                                         Case{3, 17, 16, 7, 130, 1, 2}, Case{5, 4, 3, 16, 16, 2, 4},
                                         // More channels than one depth slice of the product.
                                         Case{1, 300, 13, 8, 6, 1, 1}));

TEST(WinogradFiltersTest, PaysForManyChannelsAndFullPanels) {
  EXPECT_TRUE(WinogradFilters::Pays(32, 96, 1, 32, 32));
  EXPECT_TRUE(WinogradFilters::Pays(64, 64, 1, 16, 16));
  EXPECT_FALSE(WinogradFilters::Pays(32, 3, 64, 32, 32));
  EXPECT_FALSE(WinogradFilters::Pays(32, 16, 1, 14, 14));
  EXPECT_TRUE(WinogradFilters::Pays(32, 16, 8, 14, 14));
}

}  // namespace
}  // namespace rml::graph::kernels

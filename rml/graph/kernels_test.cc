#include "rml/graph/kernels.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/thread_pool.h"

namespace rml::graph::kernels {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

std::vector<float> Uniform(std::int64_t n, float lo, float hi, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(static_cast<std::size_t>(n));
  for (float& x : v) x = dist(rng);
  return v;
}

// |got - want| <= atol + rtol |want|, with matching infinities and NaNs.
void ExpectClose(float got, float want, float atol, float rtol, const std::string& what) {
  if (std::isnan(want)) {
    EXPECT_TRUE(std::isnan(got)) << what << ": want NaN, got " << got;
  } else if (std::isinf(want)) {
    EXPECT_EQ(got, want) << what;
  } else {
    EXPECT_LE(std::abs(got - want), atol + rtol * std::abs(want))
        << what << ": got " << got << ", want " << want;
  }
}

struct UnaryCase {
  const char* name;
  Unary op;
  float lo, hi;   // Range of the random inputs.
  bool specials;  // Also try 0, -0, tiny, large and infinite inputs.
  float atol, rtol;
};

class UnaryKernelTest : public testing::TestWithParam<std::tuple<UnaryCase, int>> {};

TEST_P(UnaryKernelTest, MatchesReference) {
  const auto& [c, threads] = GetParam();
  std::vector<float> x = Uniform(70001, c.lo, c.hi, 7);  // Not a multiple of any vector width.
  if (c.specials) {
    for (float v : {0.0f, -0.0f, 1e-8f, -1e-8f, 0.6249f, 0.6251f, -0.6251f, 20.0f, -20.0f, 87.0f,
                    -87.0f, 88.5f, -88.5f, 100.0f, -100.0f, kInf, -kInf}) {
      x.push_back(v);
    }
  }
  const auto n = static_cast<std::int64_t>(x.size());
  std::vector<float> want(x.size()), got(x.size());
  UnaryRef(c.op, x.data(), want.data(), n);
  ThreadPool pool(threads);
  UnaryFast(c.op, x.data(), got.data(), n, pool);
  for (std::size_t i = 0; i < x.size(); ++i) {
    ExpectClose(got[i], want[i], c.atol, c.rtol,
                std::string(c.name) + "(" + std::to_string(x[i]) + ")");
    if (testing::Test::HasFailure()) return;
  }
  // In place gives the same answer.
  std::vector<float> in_place = x;
  UnaryFast(c.op, in_place.data(), in_place.data(), n, pool);
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (!(std::isnan(got[i]) && std::isnan(in_place[i]))) {
      ASSERT_EQ(in_place[i], got[i]) << c.name;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Ops, UnaryKernelTest,
    testing::Combine(
        testing::Values(UnaryCase{"neg", Unary::kNeg, -10, 10, true, 0, 0},
                        UnaryCase{"abs", Unary::kAbs, -10, 10, true, 0, 0},
                        UnaryCase{"exp", Unary::kExp, -90, 90, true, 1e-37f, 4e-7f},
                        UnaryCase{"log", Unary::kLog, 1e-6f, 1e6f, false, 1e-6f, 1e-6f},
                        UnaryCase{"sqrt", Unary::kSqrt, 0, 1e6f, false, 0, 2e-7f},
                        UnaryCase{"rsqrt", Unary::kRsqrt, 1e-6f, 1e6f, false, 0, 4e-7f},
                        UnaryCase{"tanh", Unary::kTanh, -12, 12, true, 4e-7f, 4e-7f},
                        UnaryCase{"sigmoid", Unary::kSigmoid, -40, 40, true, 1e-7f, 4e-7f},
                        UnaryCase{"relu", Unary::kRelu, -10, 10, true, 0, 0},
                        UnaryCase{"silu", Unary::kSilu, -40, 40, false, 1e-6f, 1e-6f},
                        UnaryCase{"erf", Unary::kErf, -6, 6, true, 2e-7f, 0},
                        UnaryCase{"gelu_tanh", Unary::kGeluTanh, -12, 12, false, 1e-6f, 1e-6f},
                        UnaryCase{"gelu_erf", Unary::kGeluErf, -12, 12, false, 1e-6f, 1e-6f},
                        UnaryCase{"sin", Unary::kSin, -50, 50, false, 1e-6f, 0},
                        UnaryCase{"cos", Unary::kCos, -50, 50, false, 1e-6f, 0},
                        UnaryCase{"square", Unary::kSquare, -1e3f, 1e3f, false, 0, 2e-7f},
                        UnaryCase{"cube", Unary::kCube, -1e3f, 1e3f, false, 0, 4e-7f},
                        UnaryCase{"reciprocal", Unary::kReciprocal, 1e-3f, 1e3f, false, 0, 2e-7f}),
        testing::Values(1, 4)),
    [](const testing::TestParamInfo<std::tuple<UnaryCase, int>>& p) {
      return std::string(std::get<0>(p.param).name) + "_t" + std::to_string(std::get<1>(p.param));
    });

TEST(FastMathTest, ExactAndLimitingValues) {
  EXPECT_FLOAT_EQ(FastExp(0.0f), 1.0f);
  EXPECT_EQ(FastExp(-kInf), 0.0f);
  EXPECT_EQ(FastExp(-1000.0f), 0.0f);
  EXPECT_GT(FastExp(1000.0f), 1e38f);
  EXPECT_EQ(FastTanh(0.0f), 0.0f);
  EXPECT_EQ(FastTanh(kInf), 1.0f);
  EXPECT_EQ(FastTanh(-kInf), -1.0f);
  EXPECT_NEAR(FastTanh(1e-6f), 1e-6f, 1e-13f);  // No cancellation near 0.
  EXPECT_NEAR(FastErf(0.0f), 0.0f, 2e-7f);
  EXPECT_FLOAT_EQ(FastErf(10.0f), 1.0f);
}

using BinaryParam = std::tuple<Binary, Operand, Operand, int>;

class BinaryKernelTest : public testing::TestWithParam<BinaryParam> {};

std::int64_t Count(Operand layout, std::int64_t rows, std::int64_t n) {
  switch (layout) {
    case Operand::kFull:
      return rows * n;
    case Operand::kRow:
      return n;
    case Operand::kColumn:
      return rows;
    case Operand::kScalar:
      return 1;
  }
  return 0;
}

TEST_P(BinaryKernelTest, MatchesReference) {
  const auto [op, al, bl, threads] = GetParam();
  for (const auto& [rows, n] :
       {std::pair<std::int64_t, std::int64_t>{37, 129}, {1, 70001}, {3000, 7}, {600, 257}}) {
    std::vector<float> a = Uniform(Count(al, rows, n), -4, 4, 11);
    std::vector<float> b = Uniform(Count(bl, rows, n), 0.5f, 4, 12);  // Positive: safe for div.
    a[0] = NAN;  // NaN must propagate wherever it is used.
    std::vector<float> want(static_cast<std::size_t>(rows * n)), got(want.size());
    BinaryRef(op, a.data(), al, b.data(), bl, want.data(), rows, n);
    ThreadPool pool(threads);
    BinaryFast(op, a.data(), al, b.data(), bl, got.data(), rows, n, pool);
    for (std::size_t i = 0; i < want.size(); ++i) {
      ExpectClose(got[i], want[i], 0, 2e-7f, "element " + std::to_string(i));
      if (testing::Test::HasFailure()) return;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Layouts, BinaryKernelTest,
                         testing::Combine(testing::Values(Binary::kAdd, Binary::kSub, Binary::kMul,
                                                          Binary::kDiv, Binary::kMax, Binary::kMin),
                                          testing::Values(Operand::kFull, Operand::kRow,
                                                          Operand::kColumn, Operand::kScalar),
                                          testing::Values(Operand::kFull, Operand::kRow,
                                                          Operand::kColumn, Operand::kScalar),
                                          testing::Values(1, 3)));

class RowKernelTest : public testing::TestWithParam<std::tuple<std::int64_t, std::int64_t, int>> {};

TEST_P(RowKernelTest, SoftmaxLayerNormAndReductionsMatchReference) {
  const auto [rows, n, threads] = GetParam();
  ThreadPool pool(threads);
  std::vector<float> x = Uniform(rows * n, -30, 30, 21);
  if (n > 2) x[1] = -kInf;  // A masked position, as in causal attention.
  std::vector<float> want(x.size()), got(x.size());
  for (bool log : {false, true}) {
    SoftmaxRef(x.data(), want.data(), rows, n, log);
    SoftmaxFast(x.data(), got.data(), rows, n, log, pool);
    for (std::size_t i = 0; i < x.size(); ++i) {
      // log_softmax near 0 inherits the f32 rounding of log(sum) for sums near 1.
      ExpectClose(got[i], want[i], log ? 1e-6f : 1e-7f, 2e-6f,
                  (log ? "log_softmax " : "softmax ") + std::to_string(i));
      if (testing::Test::HasFailure()) return;
    }
  }

  std::vector<float> finite = Uniform(rows * n, -3, 5, 22);
  const std::vector<float> w = Uniform(n, 0.5f, 1.5f, 23);
  const std::vector<float> b = Uniform(n, -1, 1, 24);
  for (bool affine : {false, true}) {
    LayerNormRef(finite.data(), affine ? w.data() : nullptr, affine ? b.data() : nullptr,
                 want.data(), rows, n, 1e-5f);
    LayerNormFast(finite.data(), affine ? w.data() : nullptr, affine ? b.data() : nullptr,
                  got.data(), rows, n, 1e-5f, pool);
    for (std::size_t i = 0; i < finite.size(); ++i) {
      ExpectClose(got[i], want[i], 2e-6f, 2e-6f, "layer_norm " + std::to_string(i));
      if (testing::Test::HasFailure()) return;
    }
  }

  std::vector<float> reduced_want(static_cast<std::size_t>(rows)), reduced_got(reduced_want.size());
  for (Reduce op : {Reduce::kSum, Reduce::kMean, Reduce::kMax, Reduce::kMin}) {
    ReduceRowsRef(op, finite.data(), reduced_want.data(), rows, n);
    ReduceRowsFast(op, finite.data(), reduced_got.data(), rows, n, pool);
    for (std::size_t r = 0; r < reduced_want.size(); ++r) {
      // f32 accumulation over n terms of magnitude <= 5.
      ExpectClose(reduced_got[r], reduced_want[r], 5e-7f * static_cast<float>(n), 0,
                  "reduce row " + std::to_string(r));
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Shapes, RowKernelTest,
                         testing::Combine(testing::Values(1, 7, 300),
                                          testing::Values(1, 3, 16, 17, 1000, 4099),
                                          testing::Values(1, 4)));

TEST(Im2ColTest, MatchesItsDefinition) {
  for (const auto& [k, stride, pad] :
       {std::tuple<std::int64_t, std::int64_t, std::int64_t>{3, 1, 1},
        {3, 2, 1},
        {1, 1, 0},
        {2, 2, 0},
        {5, 3, 2},
        {3, 1, 2},
        {7, 2, 3},
        {4, 3, 5}}) {
    const std::int64_t c = 3, h = 7, w = 6;
    const std::vector<float> x = Uniform(c * h * w, -1, 1, 31);
    const std::int64_t oh = (h + 2 * pad - k) / stride + 1, ow = (w + 2 * pad - k) / stride + 1;
    std::vector<float> cols(static_cast<std::size_t>(c * k * k * oh * ow), NAN);
    Im2Col(x.data(), c, h, w, k, stride, pad, cols.data());
    for (std::int64_t ch = 0; ch < c; ++ch) {
      for (std::int64_t i = 0; i < k; ++i) {
        for (std::int64_t j = 0; j < k; ++j) {
          for (std::int64_t oy = 0; oy < oh; ++oy) {
            for (std::int64_t ox = 0; ox < ow; ++ox) {
              const std::int64_t iy = oy * stride + i - pad, ix = ox * stride + j - pad;
              const float want = iy >= 0 && iy < h && ix >= 0 && ix < w
                                     ? x[static_cast<std::size_t>((ch * h + iy) * w + ix)]
                                     : 0.0f;
              ASSERT_EQ(
                  cols[static_cast<std::size_t>(((ch * k + i) * k + j) * oh * ow + oy * ow + ox)],
                  want);
            }
          }
        }
      }
    }
  }
}

TEST(Im2ColTest, PositionRangesAreSlicesOfTheWhole) {
  const std::int64_t c = 2, h = 9, w = 7, k = 3, stride = 2, pad = 1;
  const std::int64_t oh = (h + 2 * pad - k) / stride + 1, ow = (w + 2 * pad - k) / stride + 1;
  const std::int64_t positions = oh * ow, patch = c * k * k;
  const std::vector<float> x = Uniform(c * h * w, -1, 1, 33);
  std::vector<float> whole(static_cast<std::size_t>(patch * positions));
  Im2Col(x.data(), c, h, w, k, stride, pad, whole.data());
  for (const auto& [first, count] : {std::pair<std::int64_t, std::int64_t>{0, positions},
                                     {0, 1},
                                     {3, 5},
                                     {ow - 1, ow + 2},
                                     {positions - 2, 2}}) {
    std::vector<float> part(static_cast<std::size_t>(patch * count), NAN);
    Im2ColPositions(x.data(), c, h, w, k, stride, pad, first, count, part.data());
    for (std::int64_t r = 0; r < patch; ++r) {
      for (std::int64_t q = 0; q < count; ++q) {
        ASSERT_EQ(part[static_cast<std::size_t>(r * count + q)],
                  whole[static_cast<std::size_t>(r * positions + first + q)])
            << "first " << first << " count " << count;
      }
    }
  }
}

TEST(Pool2dTest, MaxAndAverageMatchReference) {
  // Widths whose rows are shorter than a vector, and full vectors with a tail.
  for (const auto& [k, stride, w] : {std::tuple<std::int64_t, std::int64_t, std::int64_t>{2, 2, 11},
                                     {2, 2, 14},
                                     {2, 2, 75},
                                     {3, 1, 11},
                                     {3, 1, 75},
                                     {3, 2, 11},
                                     {3, 2, 75},
                                     {2, 3, 75},
                                     {1, 1, 11}}) {
    const std::int64_t planes = 37, h = 9;
    std::vector<float> x = Uniform(planes * h * w, -5, 5, 41);
    x[5] = NAN;  // In plane 0's first windows: max must return NaN there.
    const std::int64_t oh = (h - k) / stride + 1, ow = (w - k) / stride + 1;
    for (bool max : {true, false}) {
      std::vector<float> want(static_cast<std::size_t>(planes * oh * ow)), got(want.size());
      Pool2dRef(x.data(), planes, h, w, k, stride, max, want.data());
      for (int threads : {1, 4}) {
        ThreadPool pool(threads);
        Pool2dFast(x.data(), planes, h, w, k, stride, max, got.data(), pool);
        for (std::size_t i = 0; i < want.size(); ++i) {
          ExpectClose(got[i], want[i], 1e-6f, 1e-6f, (max ? "max " : "avg ") + std::to_string(i));
          if (testing::Test::HasFailure()) return;
        }
      }
    }
  }
}

}  // namespace
}  // namespace rml::graph::kernels

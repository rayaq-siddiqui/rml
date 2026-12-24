#include "rml/linalg/gemm.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/thread_pool.h"

namespace rml::linalg {
namespace {

std::vector<float> RandomMatrix(std::int64_t size, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(static_cast<std::size_t>(size));
  for (float& x : v) x = dist(rng);
  return v;
}

TEST(GemmRefTest, SmallKnownProduct) {
  const float a[] = {1, 2, 3, 4, 5, 6};     // 2 x 3
  const float b[] = {7, 8, 9, 10, 11, 12};  // 3 x 2
  float c[4];
  GemmRef(RowMajor(a, 2, 3, 3), RowMajor(b, 3, 2, 2), c, 2);
  EXPECT_FLOAT_EQ(c[0], 58);
  EXPECT_FLOAT_EQ(c[1], 64);
  EXPECT_FLOAT_EQ(c[2], 139);
  EXPECT_FLOAT_EQ(c[3], 154);
}

TEST(GemmRefTest, AlphaBetaAndTransposedViews) {
  const float a[] = {1, 2, 3, 4};  // A = [[1, 2], [3, 4]]
  float c[] = {1, 1, 1, 1};
  const MatrixView av = RowMajor(a, 2, 2, 2);
  // C = 2 * A^T A + 3 * C; A^T A = [[10, 14], [14, 20]].
  GemmRef(av.Transposed(), av, c, 2, 2.0f, 3.0f);
  EXPECT_FLOAT_EQ(c[0], 23);
  EXPECT_FLOAT_EQ(c[1], 31);
  EXPECT_FLOAT_EQ(c[2], 31);
  EXPECT_FLOAT_EQ(c[3], 43);
}

TEST(GemmRefTest, BetaZeroIgnoresGarbageInC) {
  const float a[] = {2};
  const float b[] = {3};
  float c[] = {std::numeric_limits<float>::quiet_NaN()};
  GemmRef(RowMajor(a, 1, 1, 1), RowMajor(b, 1, 1, 1), c, 1);
  EXPECT_FLOAT_EQ(c[0], 6);
}

TEST(GemmDeathTest, InnerDimensionsMustMatch) {
  const float x[6] = {};
  float c[6];
  EXPECT_DEATH(GemmRef(RowMajor(x, 2, 3, 3), RowMajor(x, 2, 3, 3), c, 3), "inner dimensions");
  EXPECT_DEATH(Gemm(RowMajor(x, 2, 3, 3), RowMajor(x, 2, 3, 3), c, 3), "inner dimensions");
}

// (m, n, k, transpose_a, transpose_b, threads)
using GemmCase = std::tuple<int, int, int, bool, bool, int>;
using internal::GemmKernel;

class GemmMatchesReference : public ::testing::TestWithParam<std::tuple<GemmKernel, GemmCase>> {};

TEST_P(GemmMatchesReference, WithinTolerance) {
  const GemmKernel kernel = std::get<0>(GetParam());
  if (!internal::GemmKernelSupported(kernel)) GTEST_SKIP() << "kernel not supported on this CPU";
  const auto [m, n, k, trans_a, trans_b, threads] = std::get<1>(GetParam());
  std::mt19937 rng(1234);
  const std::vector<float> a = RandomMatrix(std::int64_t{m} * k, rng);
  const std::vector<float> b = RandomMatrix(std::int64_t{k} * n, rng);
  // Stored transposed when requested, then viewed back as m x k / k x n.
  const MatrixView av =
      trans_a ? RowMajor(a.data(), k, m, m).Transposed() : RowMajor(a.data(), m, k, k);
  const MatrixView bv =
      trans_b ? RowMajor(b.data(), n, k, k).Transposed() : RowMajor(b.data(), k, n, n);
  const std::int64_t ldc = n + 3;  // Padding columns must be left alone.
  std::vector<float> init = RandomMatrix(std::int64_t{m} * ldc, rng);
  std::vector<float> expected = init;
  std::vector<float> actual = init;

  GemmRef(av, bv, expected.data(), ldc, 0.5f, -1.5f);
  ThreadPool pool(threads);
  internal::GemmWithKernel(kernel, av, bv, actual.data(), ldc, 0.5f, -1.5f, pool);
  // The same product against B packed once ahead of time.
  std::vector<float> prepacked = init;
  const PackedB packed(bv, kernel);
  GemmPackedB(av, packed, prepacked.data(), ldc, 0.5f, -1.5f, pool);

  // f32 accumulation over k terms of magnitude <= 1 against a double reference.
  const float tolerance = 1e-6f * static_cast<float>(k + 1) * 4.0f;
  for (const auto& [name, got] :
       {std::pair<const char*, const std::vector<float>*>{"Gemm", &actual},
        {"GemmPackedB", &prepacked}}) {
    for (int i = 0; i < m; ++i) {
      for (std::int64_t j = 0; j < ldc; ++j) {
        const auto idx = static_cast<std::size_t>(i * ldc + j);
        if (j < n) {
          ASSERT_NEAR((*got)[idx], expected[idx], tolerance)
              << name << " at (" << i << ", " << j << ")";
        } else {
          ASSERT_EQ((*got)[idx], init[idx]) << name << ": padding overwritten at row " << i;
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, GemmMatchesReference,
    ::testing::Combine(
        ::testing::Values(GemmKernel::kAuto, GemmKernel::kPortable, GemmKernel::kAvx2,
                          GemmKernel::kAvx512),
        ::testing::Values(
            GemmCase{1, 1, 1, false, false, 1}, GemmCase{3, 5, 7, false, false, 1},
            GemmCase{0, 4, 4, false, false, 2}, GemmCase{4, 0, 4, false, false, 2},
            GemmCase{4, 4, 0, false, false, 2}, GemmCase{17, 33, 300, false, false, 4},
            GemmCase{17, 33, 300, true, false, 4}, GemmCase{17, 33, 300, false, true, 4},
            GemmCase{17, 33, 300, true, true, 4}, GemmCase{128, 96, 513, false, false, 8},
            GemmCase{1, 1000, 64, false, true, 4}, GemmCase{1000, 1, 64, false, false, 4},
            GemmCase{97, 193, 1, false, false, 3}, GemmCase{200, 401, 257, true, true, 3},
            GemmCase{1, 3000, 700, false, false, 4}, GemmCase{1, 37, 5, true, false, 2},
            GemmCase{2, 65, 129, false, false, 1}, GemmCase{13, 33, 17, false, false, 2},
            GemmCase{25, 70, 600, false, true, 4},
            // Few rows: the streaming kernels, with full and partial column tiles.
            GemmCase{8, 784, 512, false, false, 4}, GemmCase{8, 48, 3, false, false, 1},
            GemmCase{5, 49, 300, true, false, 2}, GemmCase{7, 1, 64, false, false, 1},
            GemmCase{6, 25, 1, false, false, 1}, GemmCase{2, 4100, 70, false, false, 4},
            GemmCase{3, 97, 33, true, false, 3}, GemmCase{4, 23, 1000, false, false, 1},
            // Many rows against B packed ahead of time: several k slices and column chunks.
            GemmCase{150, 450, 600, false, false, 4}, GemmCase{33, 70, 300, false, true, 2},
            // Few tasks per thread: the column chunks are rebalanced.
            GemmCase{64, 1024, 256, false, true, 4}, GemmCase{200, 1001, 70, false, false, 3})));

// Every row count around the tile sizes, with full and partial column tiles, a
// second k slice, and the blend with C.
TEST(GemmPackedBTest, MatchesReferenceForFewRows) {
  std::mt19937 rng(79);
  ThreadPool pool(3);
  for (const GemmKernel kernel : {GemmKernel::kPortable, GemmKernel::kAvx2, GemmKernel::kAvx512}) {
    if (!internal::GemmKernelSupported(kernel)) continue;
    for (std::int64_t m = 1; m <= 33; ++m) {
      for (const auto& [k, n] :
           {std::pair<std::int64_t, std::int64_t>{7, 5}, {300, 150}, {64, 257}}) {
        const std::vector<float> a = RandomMatrix(m * k, rng);
        const std::vector<float> b = RandomMatrix(k * n, rng);
        std::vector<float> want = RandomMatrix(m * n, rng), got = want;
        GemmRef(RowMajor(a.data(), m, k, k), RowMajor(b.data(), k, n, n), want.data(), n, 1.5f,
                0.5f);
        const PackedB packed(RowMajor(b.data(), k, n, n), kernel);
        GemmPackedB(RowMajor(a.data(), m, k, k), packed, got.data(), n, 1.5f, 0.5f, pool);
        for (std::size_t i = 0; i < want.size(); ++i) {
          ASSERT_NEAR(got[i], want[i], 4e-6f * static_cast<float>(k + 1))
              << "m " << m << " k " << k << " n " << n << " at " << i;
        }
      }
    }
  }
}

// C = A B + X W + row + full, with each addend present and absent, over the row
// counts of every path and k slices past the first.
TEST(GemmPackedBTest, SumsProductsAndAddends) {
  std::mt19937 rng(83);
  ThreadPool pool(3);
  for (const GemmKernel kernel : {GemmKernel::kPortable, GemmKernel::kAvx2, GemmKernel::kAvx512}) {
    if (!internal::GemmKernelSupported(kernel)) continue;
    for (const std::int64_t m : {1, 2, 5, 8, 13, 32, 33, 101}) {
      for (const std::int64_t n : {5, 64, 257}) {
        const std::int64_t k1 = 300, k2 = 64, stride = n + 3;
        const std::vector<float> a = RandomMatrix(m * k1, rng), x = RandomMatrix(m * k2, rng);
        const std::vector<float> b = RandomMatrix(k1 * n, rng), w = RandomMatrix(k2 * n, rng);
        const std::vector<float> row = RandomMatrix(n, rng), full = RandomMatrix(m * stride, rng);
        const PackedB packed_b(RowMajor(b.data(), k1, n, n), kernel);
        const PackedB packed_w(RowMajor(w.data(), k2, n, n), kernel);
        const GemmTerm terms[] = {{RowMajor(a.data(), m, k1, k1), &packed_b},
                                  {RowMajor(x.data(), m, k2, k2), &packed_w}};
        for (int mask = 0; mask < 8; ++mask) {
          const bool two = (mask & 4) != 0;
          std::vector<float> want(static_cast<std::size_t>(m * n));
          GemmRef(terms[0].a, RowMajor(b.data(), k1, n, n), want.data(), n, 1.0f, 0.0f);
          if (two) GemmRef(terms[1].a, RowMajor(w.data(), k2, n, n), want.data(), n, 1.0f, 1.0f);
          GemmAddends addends;
          if ((mask & 1) != 0) addends.row = row.data();
          if ((mask & 2) != 0) {
            addends.full = full.data();
            addends.full_stride = stride;
          }
          std::vector<float> got = RandomMatrix(m * n, rng);
          if (two) {
            GemmPackedB(terms, got.data(), n, addends, pool);
          } else {
            GemmPackedB(terms[0].a, packed_b, got.data(), n, addends, pool);
          }
          for (std::int64_t i = 0; i < m * n; ++i) {
            const auto at = static_cast<std::size_t>(i);
            if (addends.row != nullptr) want[at] += addends.row[i % n];
            if (addends.full != nullptr) want[at] += addends.full[i / n * stride + i % n];
            ASSERT_NEAR(got[at], want[at], 4e-6f * static_cast<float>(k1 + k2))
                << "m " << m << " n " << n << " mask " << mask << " at " << i;
          }
        }
      }
    }
  }
}

TEST(GemmPackedBTest, ColumnsMatchTheWholeProduct) {
  std::mt19937 rng(89);
  ThreadPool pool(1);
  const std::int64_t n = 300;
  for (const std::int64_t k2 : {40, 300}) {  // Stored with the first product, and after it.
    for (const std::int64_t m : {1, 4, 8, 13, 101}) {
      const std::vector<float> a = RandomMatrix(m * 256, rng), x = RandomMatrix(m * k2, rng);
      const std::vector<float> b = RandomMatrix(256 * n, rng), w = RandomMatrix(k2 * n, rng);
      const std::vector<float> row = RandomMatrix(n, rng), full = RandomMatrix(m * n, rng);
      const PackedB packed_b(RowMajor(b.data(), 256, n, n)), packed_w(RowMajor(w.data(), k2, n, n));
      if (!SupportsColumns(packed_b)) GTEST_SKIP() << "no column kernel";
      const GemmTerm terms[] = {{RowMajor(a.data(), m, 256, 256), &packed_b},
                                {RowMajor(x.data(), m, k2, k2), &packed_w}};
      std::vector<float> want(static_cast<std::size_t>(m * n));
      GemmPackedB(terms, want.data(), n, {row.data(), full.data(), n}, pool);
      for (const auto& [first, cols] :
           {std::pair<std::int64_t, std::int64_t>{0, 300}, {32, 96}, {64, 5}, {288, 12}}) {
        const std::int64_t ldc = cols + 1;
        std::vector<float> got(static_cast<std::size_t>(m * ldc), -7.0f);
        GemmPackedBColumns(terms, first, cols, got.data(), ldc,
                           {row.data() + first, full.data() + first, n});
        for (std::int64_t i = 0; i < m; ++i) {
          for (std::int64_t j = 0; j < ldc; ++j) {
            const float g = got[static_cast<std::size_t>(i * ldc + j)];
            if (j == cols) {
              ASSERT_EQ(g, -7.0f) << "written past the columns";
            } else {
              ASSERT_NEAR(g, want[static_cast<std::size_t>(i * n + first + j)], 1e-4f)
                  << "m " << m << " first " << first << " at " << i << ", " << j;
            }
          }
        }
      }
    }
  }
}

TEST(GemmPanelTest, MatchesReferenceForEveryKernel) {
  std::mt19937 rng(77);
  for (const GemmKernel kernel : {GemmKernel::kPortable, GemmKernel::kAvx2, GemmKernel::kAvx512}) {
    if (!internal::GemmKernelSupported(kernel)) continue;
    for (const auto& [m, k] : {std::pair<std::int64_t, std::int64_t>{1, 1}, {13, 256}, {64, 600}}) {
      const std::vector<float> a = RandomMatrix(m * k, rng);
      const std::vector<float> bias = RandomMatrix(m, rng);
      const PackedA packed(RowMajor(a.data(), m, k, k), kernel);
      const std::int64_t width = packed.panel_cols();
      for (std::int64_t cols : {std::int64_t{1}, width / 2, width / 2 + 1, width}) {
        const std::vector<float> b = RandomMatrix(k * width, rng);
        const std::int64_t ldc = cols + 2;
        std::vector<float> want(static_cast<std::size_t>(m * ldc), 9.0f), got = want;
        GemmRef(RowMajor(a.data(), m, k, k), RowMajor(b.data(), k, cols, width), want.data(), ldc);
        for (std::int64_t p0 = 0; p0 < k; p0 += PackedA::kDepth) {
          GemmPanel(packed, p0, b.data() + p0 * width, cols, got.data(), ldc, bias.data());
        }
        for (std::int64_t i = 0; i < m; ++i) {
          for (std::int64_t j = 0; j < ldc; ++j) {
            const auto at = static_cast<std::size_t>(i * ldc + j);
            const float add = j < cols ? bias[static_cast<std::size_t>(i)] : 0.0f;
            ASSERT_NEAR(got[at], want[at] + add, 4e-6f * static_cast<float>(k + 1))
                << "m " << m << " k " << k << " cols " << cols << " at " << i << ", " << j;
          }
        }
      }
    }
  }
}

TEST(GemmPanelTest, ScatteredPanelMatchesReference) {
  if (!internal::GemmKernelSupported(GemmKernel::kAvx512)) GTEST_SKIP() << "needs AVX-512";
  std::mt19937 rng(78);
  using Runs = std::pair<std::int64_t, std::int64_t>;
  for (const auto& [m, k] : {Runs{1, 1}, Runs{13, 256}, Runs{64, 600}}) {
    const std::vector<float> a = RandomMatrix(m * k, rng);
    const std::vector<float> bias = RandomMatrix(m, rng);
    const PackedA packed(RowMajor(a.data(), m, k, k), GemmKernel::kAvx512);
    ASSERT_TRUE(ScatteredPanelSupported(packed));
    // B's rows lie in reverse order, 40 floats apart: the second run of each
    // starts 20 floats after the first. The last row ends the buffer, so a read
    // past a run shows under asan.
    std::vector<std::int64_t> offsets;
    for (std::int64_t p = 0; p < k; ++p) offsets.push_back((k - 1 - p) * 40);
    for (const auto& [n0, n1] : {Runs{16, 16}, Runs{16, 3}, Runs{7, 16}, Runs{5, 0}, Runs{1, 1}}) {
      const std::int64_t cols = n0 + n1;
      const std::vector<float> image = RandomMatrix((k - 1) * 40 + (n1 > 0 ? 20 + n1 : n0), rng);
      std::vector<float> b;
      for (const std::int64_t offset : offsets) {
        const float* row = image.data() + offset;
        b.insert(b.end(), row, row + n0);
        if (n1 > 0) b.insert(b.end(), row + 20, row + 20 + n1);
      }
      const std::int64_t ldc = cols + 2;
      std::vector<float> want(static_cast<std::size_t>(m * ldc), 9.0f), got = want;
      GemmRef(RowMajor(a.data(), m, k, k), RowMajor(b.data(), k, cols, cols), want.data(), ldc);
      const float* second = n1 > 0 ? image.data() + 20 : image.data();
      const ScatteredPanel panel{{image.data(), second}, {n0, n1}, {got.data(), got.data() + n0}};
      for (std::int64_t p0 = 0; p0 < k; p0 += PackedA::kDepth) {
        GemmScatteredPanel(packed, p0, panel, offsets.data() + p0, ldc, bias.data());
      }
      for (std::int64_t i = 0; i < m; ++i) {
        for (std::int64_t j = 0; j < ldc; ++j) {
          const auto at = static_cast<std::size_t>(i * ldc + j);
          const float add = j < cols ? bias[static_cast<std::size_t>(i)] : 0.0f;
          ASSERT_NEAR(got[at], want[at] + add, 4e-6f * static_cast<float>(k + 1))
              << "m " << m << " k " << k << " runs " << n0 << ", " << n1 << " at " << i << ", "
              << j;
        }
      }
    }
  }
}

TEST(GemmKernelTest, AutoPicksASupportedKernel) {
  EXPECT_TRUE(internal::GemmKernelSupported(internal::BestGemmKernel()));
  EXPECT_NE(internal::BestGemmKernel(), GemmKernel::kAuto);
}

}  // namespace
}  // namespace rml::linalg

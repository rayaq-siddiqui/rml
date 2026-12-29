#include "rml/llm/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/quant/dequantize.h"
#include "rml/quant/dot.h"
#include "rml/quant/ggml_type.h"
#include "rml/random/philox.h"

namespace rml::llm {
namespace {

using quant::GgmlType;

std::vector<float> RandomValues(std::int64_t size, std::uint64_t seed) {
  random::Generator gen(seed);
  std::vector<float> values(static_cast<std::size_t>(size));
  for (float& v : values) {
    v = gen.NextNormal();
  }
  return values;
}

// A matrix's bytes in `type`, encoded from f32 values.
std::vector<std::byte> Encode(GgmlType type, const std::vector<float>& values) {
  std::vector<std::byte> bytes;
  const auto append = [&](const auto& item) {
    const auto* p = reinterpret_cast<const std::byte*>(&item);
    bytes.insert(bytes.end(), p, p + sizeof(item));
  };
  switch (type) {
    case GgmlType::kF32:
      for (float v : values) append(v);
      break;
    case GgmlType::kF16:
      for (float v : values) append(Float16::FromFloat(v));
      break;
    case GgmlType::kBF16:
      for (float v : values) append(BFloat16::FromFloat(v));
      break;
    case GgmlType::kQ8_0: {
      std::vector<BlockQ8_0> blocks(values.size() / 32);
      quant::QuantizeRowQ8_0(values, blocks);
      for (const BlockQ8_0& b : blocks) append(b);
      break;
    }
    case GgmlType::kQ4_0: {
      std::vector<BlockQ4_0> blocks(values.size() / 32);
      quant::QuantizeRowQ4_0(values, blocks);
      for (const BlockQ4_0& b : blocks) append(b);
      break;
    }
    default:
      ADD_FAILURE() << "no encoder";
  }
  return bytes;
}

struct MatMulCase {
  GgmlType type;
  std::int64_t rows;
  std::int64_t cols;
  std::int64_t n;
};

class MatMulTest : public testing::TestWithParam<MatMulCase> {};

TEST_P(MatMulTest, MatchesReferenceExactly) {
  const auto [type, rows, cols, n] = GetParam();
  const std::vector<std::byte> bytes = Encode(type, RandomValues(rows * cols, 1));
  Expected<WeightMatrix> w = MakeWeightMatrix(type, rows, cols, bytes);
  ASSERT_TRUE(w.has_value()) << w.status().message();
  const std::vector<float> x = RandomValues(n * cols, 2);
  std::vector<float> expected(static_cast<std::size_t>(n * rows));
  MatMulRef(*w, x.data(), n, expected.data());

  std::vector<float> serial(expected.size(), NAN);
  MatMul(*w, x.data(), n, serial.data(), nullptr);
  EXPECT_EQ(serial, expected);
  ThreadPool pool(4);
  std::vector<float> threaded(expected.size(), NAN);
  MatMul(*w, x.data(), n, threaded.data(), &pool);
  EXPECT_EQ(threaded, expected);
}

INSTANTIATE_TEST_SUITE_P(Types, MatMulTest,
                         testing::Values(MatMulCase{GgmlType::kF32, 7, 64, 1},
                                         MatMulCase{GgmlType::kF16, 40, 320, 3},
                                         MatMulCase{GgmlType::kBF16, 33, 96, 2},
                                         MatMulCase{GgmlType::kQ8_0, 50, 544, 1},
                                         MatMulCase{GgmlType::kQ8_0, 19, 64, 5},
                                         MatMulCase{GgmlType::kQ4_0, 64, 288, 4}));

class QuantizedMatMulTest : public testing::TestWithParam<MatMulCase> {};

TEST_P(QuantizedMatMulTest, IsTheInt8DotOfEachRow) {
  const auto [type, rows, cols, n] = GetParam();
  const std::vector<std::byte> bytes = Encode(type, RandomValues(rows * cols, 3));
  Expected<WeightMatrix> w = MakeWeightMatrix(type, rows, cols, bytes);
  ASSERT_TRUE(w.has_value()) << w.status().message();
  const std::vector<float> x = RandomValues(n * cols, 4);
  std::vector<std::byte> scratch(QuantizedInputBytes(*w, n));
  ASSERT_GT(scratch.size(), 0u);

  const quant::GgmlType act = *quant::DotActivationType(type);
  std::vector<std::byte> xq(scratch.size());
  ASSERT_TRUE(quant::QuantizeActivations(act, x, xq).ok());
  const std::size_t x_row_bytes = xq.size() / static_cast<std::size_t>(n);
  std::vector<float> expected(static_cast<std::size_t>(n * rows));
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t r = 0; r < rows; ++r) {
      expected[static_cast<std::size_t>(t * rows + r)] = quant::VecDot(
          type, w->Row(r).data(), xq.data() + static_cast<std::size_t>(t) * x_row_bytes, cols);
    }
  }
  ThreadPool pool(4);
  std::vector<float> y(expected.size(), NAN);
  MatMul(*w, x.data(), n, y.data(), &pool, scratch);

  // Quantizing an activation moves it by at most half a step, max|x| / 254
  // (both activation formats are symmetric with q in [-127, 127]).
  std::vector<float> exact(expected.size());
  MatMulRef(*w, x.data(), n, exact.data());
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < rows; ++r) {
    DequantizeRow(*w, r, row);
    for (std::int64_t t = 0; t < n; ++t) {
      float max_x = 0.0f;
      float sum_w = 0.0f;
      for (std::int64_t i = 0; i < cols; ++i) {
        max_x = std::max(max_x, std::fabs(x[static_cast<std::size_t>(t * cols + i)]));
        sum_w += std::fabs(row[static_cast<std::size_t>(i)]);
      }
      const std::size_t i = static_cast<std::size_t>(t * rows + r);
      // The panel kernels may add the blocks up in another order.
      EXPECT_NEAR(y[i], expected[i], 1e-6f * max_x * sum_w) << r << ", " << t;
      EXPECT_NEAR(y[i], exact[i], max_x / 254.0f * sum_w * 1.01f + 1e-3f) << r << ", " << t;
    }
  }
}

// Enough inputs and rows for the K-quants' panel kernels, with a remainder of
// both; every product must still be the row's dot product.
TEST(QuantizedMatMulTest, KQuantBatchesEqualOneInputAtATime) {
  constexpr std::int64_t kCols = 512;
  constexpr std::int64_t kInputs = 71;
  const std::vector<float> x = RandomValues(kInputs * kCols, 4);
  ThreadPool pool(4);
  for (const GgmlType type : {GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K}) {
    for (const std::int64_t rows : {16, 37}) {
      // Any bytes are valid weights; 0x3B masks keep every f16 scale finite.
      std::vector<std::byte> bytes(static_cast<std::size_t>(rows * kCols) /
                                   quant::GgmlBlockElems(type) * quant::GgmlBlockBytes(type));
      for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::byte>((i * 2654435761U >> 13) & 0x3B);
      }
      Expected<WeightMatrix> w = MakeWeightMatrix(type, rows, kCols, bytes);
      ASSERT_TRUE(w.has_value()) << w.status().message();
      std::vector<std::byte> scratch(QuantizedInputBytes(*w, kInputs));
      std::vector<float> y(static_cast<std::size_t>(kInputs * rows), NAN);
      MatMul(*w, x.data(), kInputs, y.data(), &pool, scratch);
      std::vector<float> one(static_cast<std::size_t>(rows));
      std::vector<float> row(static_cast<std::size_t>(kCols));
      for (std::int64_t t = 0; t < kInputs; ++t) {
        MatMul(*w, x.data() + t * kCols, 1, one.data(), nullptr, scratch);
        for (std::int64_t r = 0; r < rows; ++r) {
          DequantizeRow(*w, r, row);
          float magnitude = 0.0f;
          for (std::int64_t i = 0; i < kCols; ++i) {
            magnitude += std::fabs(row[static_cast<std::size_t>(i)] *
                                   x[static_cast<std::size_t>(t * kCols + i)]);
          }
          EXPECT_NEAR(y[static_cast<std::size_t>(t * rows + r)], one[static_cast<std::size_t>(r)],
                      2e-6f * magnitude)
              << quant::GgmlTypeName(type) << " input " << t << " row " << r;
        }
      }
    }
  }
}

// A batch too large for the L2 cache is multiplied a part of the columns at a
// time, which must not show in the bits.
TEST(QuantizedMatMulTest, WideBatchesInPartsEqualSmallOnes) {
  constexpr GgmlType kType = GgmlType::kQ6_K;
  if (!quant::HasBatchDots(kType)) GTEST_SKIP() << "no batches on this CPU";
  constexpr std::int64_t kRows = 144;
  constexpr std::int64_t kCols = 12288;
  constexpr std::int64_t kInputs = 100;
  constexpr std::int64_t kFew = 25;
  const std::vector<float> x = RandomValues(kInputs * kCols, 8);
  std::vector<std::byte> bytes(static_cast<std::size_t>(kRows * kCols) /
                               quant::GgmlBlockElems(kType) * quant::GgmlBlockBytes(kType));
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<std::byte>((i * 2654435761U >> 13) & 0x3B);
  }
  Expected<WeightMatrix> w = MakeWeightMatrix(kType, kRows, kCols, bytes);
  ASSERT_TRUE(w.has_value()) << w.status().message();
  std::vector<std::byte> scratch(QuantizedInputBytes(*w, kInputs));
  std::vector<float> few(static_cast<std::size_t>(kInputs * kRows), 1.0f);
  for (std::int64_t t = 0; t < kInputs; t += kFew) {
    MatMul(*w, x.data() + t * kCols, kFew, few.data() + t * kRows, nullptr, scratch,
           /*accumulate=*/true);
  }
  ThreadPool threads(4);
  for (ThreadPool* pool : {static_cast<ThreadPool*>(nullptr), &threads}) {
    std::vector<float> y(few.size(), 1.0f);
    MatMul(*w, x.data(), kInputs, y.data(), pool, scratch, /*accumulate=*/true);
    EXPECT_EQ(y, few);
  }
}

TEST(QuantizedMatMulTest, AsSinglesGivesEveryInputItsOwnBits) {
  constexpr std::int64_t kRows = 37;
  constexpr std::int64_t kCols = 544;
  constexpr std::int64_t kInputs = 33;
  const std::vector<float> x = RandomValues(kInputs * kCols, 4);
  ThreadPool pool(4);
  for (const GgmlType type : {GgmlType::kF16, GgmlType::kQ8_0, GgmlType::kQ4_0}) {
    const std::vector<std::byte> bytes = Encode(type, RandomValues(kRows * kCols, 3));
    Expected<WeightMatrix> w = MakeWeightMatrix(type, kRows, kCols, bytes);
    ASSERT_TRUE(w.has_value()) << w.status().message();
    std::vector<std::byte> scratch(QuantizedInputBytes(*w, kInputs));
    std::vector<float> singles(static_cast<std::size_t>(kInputs * kRows), NAN);
    for (std::int64_t t = 0; t < kInputs; ++t) {
      MatMul(*w, x.data() + t * kCols, 1, singles.data() + t * kRows, &pool, scratch);
    }
    for (const std::int64_t n : {2, 3, 4, 7, 33}) {
      std::vector<float> y(static_cast<std::size_t>(n * kRows), NAN);
      MatMul(*w, x.data(), n, y.data(), &pool, scratch, /*accumulate=*/false, Products::kAsSingles);
      EXPECT_EQ(y, std::vector<float>(singles.begin(), singles.begin() + n * kRows))
          << quant::GgmlTypeName(type) << " " << n;
    }
  }
}

TEST(QuantizedMatMulTest, FallsBackWithoutEnoughScratch) {
  const std::vector<std::byte> bytes = Encode(GgmlType::kQ8_0, RandomValues(4 * 64, 5));
  Expected<WeightMatrix> w = MakeWeightMatrix(GgmlType::kQ8_0, 4, 64, bytes);
  ASSERT_TRUE(w.has_value());
  const std::vector<float> x = RandomValues(64, 6);
  std::vector<float> expected(4);
  MatMulRef(*w, x.data(), 1, expected.data());
  std::vector<std::byte> scratch(QuantizedInputBytes(*w, 1) - 1);
  std::vector<float> y(4);
  MatMul(*w, x.data(), 1, y.data(), nullptr, scratch);
  EXPECT_EQ(y, expected);
}

TEST(QuantizedMatMulTest, FloatWeightsNeedNoScratch) {
  const std::vector<std::byte> bytes = Encode(GgmlType::kF16, RandomValues(64, 7));
  Expected<WeightMatrix> w = MakeWeightMatrix(GgmlType::kF16, 1, 64, bytes);
  ASSERT_TRUE(w.has_value());
  EXPECT_EQ(QuantizedInputBytes(*w, 8), 0u);
}

INSTANTIATE_TEST_SUITE_P(Types, QuantizedMatMulTest,
                         testing::Values(MatMulCase{GgmlType::kQ8_0, 50, 544, 1},
                                         MatMulCase{GgmlType::kQ8_0, 19, 64, 5},
                                         MatMulCase{GgmlType::kQ4_0, 64, 288, 4}));

// The fused products must equal the unfused ones exactly: same quantized
// input, same dot products, same float operations after them.
class FusedMatMulTest : public testing::TestWithParam<MatMulCase> {
 protected:
  WeightMatrix Matrix(std::int64_t rows, std::uint64_t seed) {
    const auto [type, unused_rows, cols, unused_n] = GetParam();
    storage_.push_back(Encode(type, RandomValues(rows * cols, seed)));
    Expected<WeightMatrix> w = MakeWeightMatrix(type, rows, cols, storage_.back());
    EXPECT_TRUE(w.has_value()) << w.status().message();
    return *w;
  }

  std::vector<std::vector<std::byte>> storage_;
};

TEST_P(FusedMatMulTest, ManyEqualsOneMatMulEach) {
  const auto [type, rows, cols, n] = GetParam();
  storage_.reserve(3);
  const WeightMatrix q = Matrix(rows, 10);
  const WeightMatrix k = Matrix(rows / 2 + 1, 11);
  const WeightMatrix v = Matrix(rows / 2 + 1, 12);
  const std::vector<float> x = RandomValues(n * cols, 13);
  std::vector<std::byte> scratch(QuantizedInputBytes(q, n));
  ThreadPool pool(4);
  for (ThreadPool* p : {static_cast<ThreadPool*>(nullptr), &pool}) {
    std::vector<std::vector<float>> expected;
    std::vector<std::vector<float>> got;
    for (const WeightMatrix* w : {&q, &k, &v}) {
      expected.emplace_back(static_cast<std::size_t>(n * w->rows));
      MatMul(*w, x.data(), n, expected.back().data(), p, scratch);
      got.emplace_back(expected.back().size(), NAN);
    }
    const WeightMatrix* ws[] = {&q, &k, &v};
    float* ys[] = {got[0].data(), got[1].data(), got[2].data()};
    MatMulMany(ws, x.data(), n, ys, p, scratch);
    EXPECT_EQ(got, expected);
  }
}

TEST_P(FusedMatMulTest, GluEqualsTwoMatMulsAndGlu) {
  const auto [type, rows, cols, n] = GetParam();
  storage_.reserve(2);
  const WeightMatrix gate = Matrix(rows, 20);
  const WeightMatrix up = Matrix(rows, 21);
  const std::vector<float> x = RandomValues(n * cols, 22);
  std::vector<std::byte> scratch(QuantizedInputBytes(gate, n));
  ThreadPool pool(4);
  for (ThreadPool* p : {static_cast<ThreadPool*>(nullptr), &pool}) {
    std::vector<float> g(static_cast<std::size_t>(n * rows));
    std::vector<float> u(g.size());
    MatMul(gate, x.data(), n, g.data(), p, scratch);
    MatMul(up, x.data(), n, u.data(), p, scratch);
    for (GluActivation activation : {GluActivation::kSilu, GluActivation::kGeluTanh}) {
      std::vector<float> expected(g.size());
      Glu(activation, g.data(), u.data(), n * rows, expected.data());
      std::vector<float> got(g.size(), NAN);
      MatMulGlu(gate, up, activation, x.data(), n, got.data(), p, scratch);
      EXPECT_EQ(got, expected);
    }
  }
}

TEST_P(FusedMatMulTest, AccumulateAddsToTheOutput) {
  const auto [type, rows, cols, n] = GetParam();
  const WeightMatrix w = Matrix(rows, 30);
  const std::vector<float> x = RandomValues(n * cols, 31);
  const std::vector<float> residual = RandomValues(n * rows, 32);
  std::vector<std::byte> scratch(QuantizedInputBytes(w, n));
  ThreadPool pool(4);
  std::vector<float> expected(residual.size());
  MatMul(w, x.data(), n, expected.data(), &pool, scratch);
  for (std::size_t i = 0; i < expected.size(); ++i) expected[i] = residual[i] + expected[i];
  std::vector<float> got = residual;
  MatMul(w, x.data(), n, got.data(), &pool, scratch, /*accumulate=*/true);
  EXPECT_EQ(got, expected);
}

INSTANTIATE_TEST_SUITE_P(Types, FusedMatMulTest,
                         testing::Values(MatMulCase{GgmlType::kF32, 9, 64, 1},
                                         MatMulCase{GgmlType::kF16, 40, 320, 70},
                                         MatMulCase{GgmlType::kQ8_0, 50, 544, 1},
                                         MatMulCase{GgmlType::kQ4_0, 37, 288, 3}));

TEST(MatMulTest, F32ReferenceIsTheProduct) {
  const std::vector<float> values = {1, 2, 3, 4, 5, 6};
  const std::vector<std::byte> bytes = Encode(GgmlType::kF32, values);
  Expected<WeightMatrix> w = MakeWeightMatrix(GgmlType::kF32, 2, 3, bytes);
  ASSERT_TRUE(w.has_value());
  const std::vector<float> x = {1, 0, -1, 2, 2, 2};
  std::vector<float> y(4);
  MatMulRef(*w, x.data(), 2, y.data());
  EXPECT_EQ(y, (std::vector<float>{-2, -2, 12, 30}));
}

TEST(MakeWeightMatrixTest, RejectsBadShapesAndTypes) {
  const std::vector<std::byte> bytes(34 * 2);
  EXPECT_TRUE(MakeWeightMatrix(GgmlType::kQ8_0, 2, 32, bytes).has_value());
  EXPECT_EQ(MakeWeightMatrix(GgmlType::kQ8_0, 2, 48, bytes).status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(MakeWeightMatrix(GgmlType::kQ8_0, 3, 32, bytes).status().code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(MakeWeightMatrix(GgmlType::kI32, 1, 17, bytes).status().code(),
            StatusCode::kUnsupported);
}

TEST(DequantizeRowTest, ReadsOneEmbedding) {
  const std::vector<float> values = {1, 2, 3, 4, 5, 6};
  const std::vector<std::byte> bytes = Encode(GgmlType::kF16, values);
  Expected<WeightMatrix> w = MakeWeightMatrix(GgmlType::kF16, 3, 2, bytes);
  ASSERT_TRUE(w.has_value());
  std::vector<float> row(2);
  DequantizeRow(*w, 1, row);
  EXPECT_EQ(row, (std::vector<float>{3, 4}));
}

TEST(KernelsTest, RmsNorm) {
  const std::vector<float> x = {3, 4};
  const std::vector<float> weight = {1, 2};
  std::vector<float> out(2);
  RmsNorm(x.data(), weight.data(), 2, 0.0f, out.data());
  const float rms = std::sqrt(12.5f);
  EXPECT_FLOAT_EQ(out[0], 3 / rms);
  EXPECT_FLOAT_EQ(out[1], 8 / rms);
}

TEST(KernelsTest, SwiGlu) {
  const std::vector<float> gate = {0, 1, -2};
  const std::vector<float> up = {5, 2, 3};
  std::vector<float> out(3);
  Glu(GluActivation::kSilu, gate.data(), up.data(), 3, out.data());
  EXPECT_FLOAT_EQ(out[0], 0);
  EXPECT_FLOAT_EQ(out[1], 2 / (1 + std::exp(-1.0f)));
  EXPECT_FLOAT_EQ(out[2], -6 / (1 + std::exp(2.0f)));
}

TEST(KernelsTest, GeGlu) {
  const std::vector<float> gate = {0, 1.5f, -2};
  const std::vector<float> up = {5, 2, 3};
  std::vector<float> out(3);
  Glu(GluActivation::kGeluTanh, gate.data(), up.data(), 3, out.data());
  // torch.nn.functional.gelu(x, approximate="tanh") at 1.5 and -2.
  EXPECT_FLOAT_EQ(out[0], 0);
  EXPECT_NEAR(out[1], 2 * 1.3995715f, 1e-5f);
  EXPECT_NEAR(out[2], 3 * -0.04540230f, 1e-6f);
}

TEST(KernelsTest, SoftmaxIsStableForLargeInputs) {
  std::vector<float> x = {1000, 1001, 1002};
  Softmax(x.data(), 3);
  const float z = 1 + std::exp(1.0f) + std::exp(2.0f);
  EXPECT_NEAR(x[0], 1 / z, 1e-6);
  EXPECT_NEAR(x[2], std::exp(2.0f) / z, 1e-6);
}

}  // namespace
}  // namespace rml::llm

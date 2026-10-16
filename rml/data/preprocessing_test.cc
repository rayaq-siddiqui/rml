#include "rml/data/preprocessing.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/tensor.h"

namespace rml::data {
namespace {

// Column 0 is 1..4, column 1 is constant 5.
Tensor Features() { return Tensor::FromValues({4, 2}, {1, 5, 2, 5, 3, 5, 4, 5}); }

TEST(StandardScalerTest, ZeroMeanUnitVariance) {
  StandardScaler scaler;
  scaler.Fit(Features());
  EXPECT_FLOAT_EQ(scaler.mean().data<float>()[0], 2.5f);
  EXPECT_NEAR(scaler.stddev().data<float>()[0], std::sqrt(1.25f), 1e-6);
  const Tensor z = scaler.Transform(Features());
  EXPECT_NEAR(MeanAll(z.Select(1, 0)), 0, 1e-6);
  EXPECT_NEAR(MeanAll(Square(z.Select(1, 0))), 1, 1e-5);
  // The constant column maps to zero rather than NaN.
  EXPECT_EQ(MaxAll(Abs(z.Select(1, 1))), 0);
  EXPECT_TRUE(AllClose(scaler.InverseTransform(z), Features(), 1e-6f, 1e-6f));
}

TEST(MinMaxScalerTest, MapsToTheRange) {
  MinMaxScaler scaler(-1, 1);
  scaler.Fit(Features());
  const Tensor z = scaler.Transform(Features());
  EXPECT_FLOAT_EQ(z.data<float>()[0], -1);
  EXPECT_FLOAT_EQ(z.data<float>()[6], 1);
  EXPECT_FLOAT_EQ(z.data<float>()[1], -1);
  EXPECT_TRUE(AllClose(scaler.InverseTransform(z).Select(1, 0), Features().Select(1, 0)));
}

TEST(ScalerDeathTest, NeedsFitAndMatchingColumns) {
  StandardScaler scaler;
  EXPECT_DEATH(scaler.Transform(Features()), "Fit");
  scaler.Fit(Features());
  EXPECT_DEATH(scaler.Transform(Tensor::Zeros({2, 3})), "column count");
}

TEST(MeanImputerTest, FillsNansWithTrainingMeans) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const Tensor x = Tensor::FromValues({3, 2}, {1, nan, nan, nan, 3, nan});
  MeanImputer imputer;
  imputer.Fit(x);
  const Tensor filled = imputer.Transform(x);
  EXPECT_EQ(filled.data<float>()[0], 1);
  EXPECT_EQ(filled.data<float>()[2], 2);
  EXPECT_EQ(filled.data<float>()[1], 0);  // all-NaN column
}

TEST(OneHotTest, KeepsLeadingShape) {
  const Tensor y = Tensor::FromValues<std::int32_t>({2, 2}, std::vector<std::int32_t>{0, 2, 1, 2});
  const Tensor h = OneHot(y, 3);
  EXPECT_EQ(h.shape(), Shape({2, 2, 3}));
  EXPECT_EQ(h.dtype(), DType::kF32);
  EXPECT_TRUE(AllClose(Sum(h, -1), Tensor::Full({2, 2}, 1)));
  EXPECT_EQ(h.data<float>()[5], 1);
  EXPECT_DEATH(OneHot(y, 2), "out of range");
}

TEST(BalancedClassWeightsTest, InverselyProportionalToCounts) {
  const Tensor y = Tensor::FromValues<std::int32_t>({4}, std::vector<std::int32_t>{0, 0, 0, 1});
  const Tensor w = BalancedClassWeights(y, 3);
  EXPECT_FLOAT_EQ(w.data<float>()[0], 4.0f / 9);
  EXPECT_FLOAT_EQ(w.data<float>()[1], 4.0f / 3);
  EXPECT_EQ(w.data<float>()[2], 0);
}

}  // namespace
}  // namespace rml::data

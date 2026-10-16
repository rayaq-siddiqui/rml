#include "rml/core/dtype.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <random>

namespace rml {
namespace {

TEST(DType, StorageBytes) {
  EXPECT_EQ(dtype_storage_bytes(DType::kF32, 10), 40u);
  EXPECT_EQ(dtype_storage_bytes(DType::kBF16, 10), 20u);
  EXPECT_EQ(dtype_storage_bytes(DType::kQ8_0, 64), 68u);
  EXPECT_EQ(dtype_storage_bytes(DType::kQ4_0, 64), 36u);
  EXPECT_TRUE(dtype_is_quantized(DType::kQ4_0));
  EXPECT_FALSE(dtype_is_quantized(DType::kF16));
  EXPECT_EQ(dtype_name(DType::kQ8_0), "q8_0");
  EXPECT_EQ(dtype_of_v<Float16>, DType::kF16);
}

TEST(DTypeDeathTest, PartialBlockAborts) {
  EXPECT_DEATH((void)dtype_storage_bytes(DType::kQ4_0, 33), "whole number of blocks");
}

TEST(Float16, KnownValues) {
  EXPECT_EQ(Float16::from_float(0.0f).bits, 0x0000);
  EXPECT_EQ(Float16::from_float(-0.0f).bits, 0x8000);
  EXPECT_EQ(Float16::from_float(1.0f).bits, 0x3c00);
  EXPECT_EQ(Float16::from_float(-2.0f).bits, 0xc000);
  EXPECT_EQ(Float16::from_float(65504.0f).bits, 0x7bff);
  EXPECT_EQ(Float16::from_float(65519.0f).bits, 0x7bff);
  EXPECT_EQ(Float16::from_float(65520.0f).bits, 0x7c00);
  EXPECT_EQ(Float16::from_float(std::ldexp(1.0f, -24)).bits, 0x0001);
  EXPECT_EQ(Float16::from_float(std::ldexp(1.0f, -25)).bits, 0x0000);
  EXPECT_EQ(Float16::from_float(std::ldexp(1.5f, -25)).bits, 0x0001);
  EXPECT_EQ(Float16::from_float(std::numeric_limits<float>::infinity()).bits, 0x7c00);
  EXPECT_TRUE(std::isnan(Float16::from_float(std::nanf("")).to_float()));
}

TEST(Float16, TiesRoundToEven) {
  // 1 + 2^-11 is halfway between 1 and the next half (1 + 2^-10): round down to even.
  EXPECT_EQ(Float16::from_float(1.0f + std::ldexp(1.0f, -11)).bits, 0x3c00);
  // 1 + 3 * 2^-11 is halfway between 1+2^-10 (odd) and 1+2^-9 (even): round up.
  EXPECT_EQ(Float16::from_float(1.0f + 3 * std::ldexp(1.0f, -11)).bits, 0x3c02);
}

TEST(Float16, EveryHalfRoundTrips) {
  for (std::uint32_t b = 0; b <= 0xffff; ++b) {
    const Float16 h = Float16::from_bits(static_cast<std::uint16_t>(b));
    const float f = h.to_float();
    if (std::isnan(f)) {
      EXPECT_TRUE(std::isnan(Float16::from_float(f).to_float())) << b;
      continue;
    }
    EXPECT_EQ(Float16::from_float(f).bits, h.bits) << std::hex << b;
  }
}

#if defined(__FLT16_MAX__)
TEST(Float16, MatchesCompilerConversion) {
  std::mt19937 rng(42);
  std::uniform_int_distribution<std::uint32_t> bits;
  for (int i = 0; i < 1'000'000; ++i) {
    std::uint32_t raw = bits(rng);
    float f;
    std::memcpy(&f, &raw, 4);
    if (std::isnan(f)) continue;
    const _Float16 expected = static_cast<_Float16>(f);
    std::uint16_t expected_bits;
    std::memcpy(&expected_bits, &expected, 2);
    ASSERT_EQ(Float16::from_float(f).bits, expected_bits) << std::hex << raw;
  }
}
#endif

TEST(BFloat16, KnownValues) {
  EXPECT_EQ(BFloat16::from_float(1.0f).bits, 0x3f80);
  EXPECT_EQ(BFloat16::from_float(-2.0f).bits, 0xc000);
  EXPECT_EQ(BFloat16::from_bits(0x3f80).to_float(), 1.0f);
  // 1 + 2^-8 is a tie between 1 (even) and 1 + 2^-7: rounds to 1.
  EXPECT_EQ(BFloat16::from_float(1.0f + std::ldexp(1.0f, -8)).bits, 0x3f80);
  EXPECT_EQ(BFloat16::from_float(1.0f + 3 * std::ldexp(1.0f, -8)).bits, 0x3f82);
  EXPECT_TRUE(std::isnan(BFloat16::from_float(std::nanf("")).to_float()));
}

TEST(BFloat16, EveryValueRoundTrips) {
  for (std::uint32_t b = 0; b <= 0xffff; ++b) {
    const BFloat16 h = BFloat16::from_bits(static_cast<std::uint16_t>(b));
    const float f = h.to_float();
    if (std::isnan(f)) continue;
    EXPECT_EQ(BFloat16::from_float(f).bits, h.bits) << std::hex << b;
  }
}

}  // namespace
}  // namespace rml

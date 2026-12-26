#include "rml/core/dtype.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "gtest/gtest.h"

namespace rml {
namespace {

TEST(DType, StorageBytes) {
  EXPECT_EQ(DTypeStorageBytes(DType::kF32, 10), 40u);
  EXPECT_EQ(DTypeStorageBytes(DType::kBF16, 10), 20u);
  EXPECT_EQ(DTypeStorageBytes(DType::kQ8_0, 64), 68u);
  EXPECT_EQ(DTypeStorageBytes(DType::kQ4_0, 64), 36u);
  EXPECT_TRUE(DTypeIsQuantized(DType::kQ4_0));
  EXPECT_FALSE(DTypeIsQuantized(DType::kF16));
  EXPECT_EQ(DTypeName(DType::kQ8_0), "q8_0");
  EXPECT_EQ(kDTypeOf<Float16>, DType::kF16);
}

TEST(DTypeDeathTest, PartialBlockAborts) {
  EXPECT_DEATH((void)DTypeStorageBytes(DType::kQ4_0, 33), "whole number of blocks");
}

TEST(Float16, KnownValues) {
  EXPECT_EQ(Float16::FromFloat(0.0f).bits, 0x0000);
  EXPECT_EQ(Float16::FromFloat(-0.0f).bits, 0x8000);
  EXPECT_EQ(Float16::FromFloat(1.0f).bits, 0x3c00);
  EXPECT_EQ(Float16::FromFloat(-2.0f).bits, 0xc000);
  EXPECT_EQ(Float16::FromFloat(65504.0f).bits, 0x7bff);
  EXPECT_EQ(Float16::FromFloat(65519.0f).bits, 0x7bff);
  EXPECT_EQ(Float16::FromFloat(65520.0f).bits, 0x7c00);
  EXPECT_EQ(Float16::FromFloat(std::ldexp(1.0f, -24)).bits, 0x0001);
  EXPECT_EQ(Float16::FromFloat(std::ldexp(1.0f, -25)).bits, 0x0000);
  EXPECT_EQ(Float16::FromFloat(std::ldexp(1.5f, -25)).bits, 0x0001);
  EXPECT_EQ(Float16::FromFloat(std::numeric_limits<float>::infinity()).bits, 0x7c00);
  EXPECT_TRUE(std::isnan(Float16::FromFloat(std::nanf("")).ToFloat()));
}

TEST(Float16, TiesRoundToEven) {
  // 1 + 2^-11 is halfway between 1 and the next half (1 + 2^-10): round down to even.
  EXPECT_EQ(Float16::FromFloat(1.0f + std::ldexp(1.0f, -11)).bits, 0x3c00);
  // 1 + 3 * 2^-11 is halfway between 1+2^-10 (odd) and 1+2^-9 (even): round up.
  EXPECT_EQ(Float16::FromFloat(1.0f + 3 * std::ldexp(1.0f, -11)).bits, 0x3c02);
}

TEST(Float16, EveryHalfRoundTrips) {
  for (std::uint32_t b = 0; b <= 0xffff; ++b) {
    const Float16 h = Float16::FromBits(static_cast<std::uint16_t>(b));
    const float f = h.ToFloat();
    if (std::isnan(f)) {
      EXPECT_TRUE(std::isnan(Float16::FromFloat(f).ToFloat())) << b;
      continue;
    }
    EXPECT_EQ(Float16::FromFloat(f).bits, h.bits) << std::hex << b;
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
    ASSERT_EQ(Float16::FromFloat(f).bits, expected_bits) << std::hex << raw;
  }
}
#endif

TEST(Float16, BulkNarrowingMatchesFromFloat) {
  // Every f32 exponent and sign, with mantissas that round down, up, to even
  // and up into the next exponent.
  std::vector<float> floats;
  for (std::uint32_t top = 0; top < (1U << 9); ++top) {
    for (const std::uint32_t mantissa : {0x0U, 0x1U, 0xFFFU, 0x1000U, 0x1001U, 0x2FFFU, 0x3000U,
                                         0x400000U, 0x7FEFFFU, 0x7FF000U, 0x7FFFFFU}) {
      floats.push_back(std::bit_cast<float>((top << 23) | mantissa));
    }
  }
  std::vector<Float16> halves(floats.size());
  FloatToHalf(floats.data(), halves.data(), floats.size());
  for (std::size_t i = 0; i < floats.size(); ++i) {
    if (std::isnan(floats[i])) {
      EXPECT_TRUE(std::isnan(halves[i].ToFloat())) << floats[i];
      continue;
    }
    EXPECT_EQ(halves[i].bits, Float16::FromFloat(floats[i]).bits) << floats[i];
  }
}

TEST(Float16, BulkConversionMatchesToFloatForEveryHalf) {
  std::vector<Float16> halves(1 << 16);
  for (std::uint32_t b = 0; b < halves.size(); ++b) {
    halves[b] = Float16::FromBits(static_cast<std::uint16_t>(b));
  }
  std::vector<float> floats(halves.size());
  HalfToFloat(halves.data(), floats.data(), halves.size());
  for (std::size_t b = 0; b < halves.size(); ++b) {
    if (std::isnan(halves[b].ToFloat())) {
      EXPECT_TRUE(std::isnan(floats[b])) << std::hex << b;
      continue;
    }
    EXPECT_EQ(std::bit_cast<std::uint32_t>(floats[b]),
              std::bit_cast<std::uint32_t>(halves[b].ToFloat()))
        << std::hex << b;
  }
}

TEST(BFloat16, KnownValues) {
  EXPECT_EQ(BFloat16::FromFloat(1.0f).bits, 0x3f80);
  EXPECT_EQ(BFloat16::FromFloat(-2.0f).bits, 0xc000);
  EXPECT_EQ(BFloat16::FromBits(0x3f80).ToFloat(), 1.0f);
  // 1 + 2^-8 is a tie between 1 (even) and 1 + 2^-7: rounds to 1.
  EXPECT_EQ(BFloat16::FromFloat(1.0f + std::ldexp(1.0f, -8)).bits, 0x3f80);
  EXPECT_EQ(BFloat16::FromFloat(1.0f + 3 * std::ldexp(1.0f, -8)).bits, 0x3f82);
  EXPECT_TRUE(std::isnan(BFloat16::FromFloat(std::nanf("")).ToFloat()));
}

TEST(BFloat16, EveryValueRoundTrips) {
  for (std::uint32_t b = 0; b <= 0xffff; ++b) {
    const BFloat16 h = BFloat16::FromBits(static_cast<std::uint16_t>(b));
    const float f = h.ToFloat();
    if (std::isnan(f)) continue;
    EXPECT_EQ(BFloat16::FromFloat(f).bits, h.bits) << std::hex << b;
  }
}

}  // namespace
}  // namespace rml

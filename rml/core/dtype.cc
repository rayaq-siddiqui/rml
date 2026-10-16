#include "rml/core/dtype.h"

#include "rml/core/check.h"

namespace rml {

namespace {

struct DTypeInfo {
  std::string_view name;
  std::size_t block_elems;
  std::size_t block_bytes;
  bool quantized;
  bool floating;
};

constexpr DTypeInfo kInfo[] = {
    {"f32", 1, 4, false, true},
    {"f16", 1, 2, false, true},
    {"bf16", 1, 2, false, true},
    {"i8", 1, 1, false, false},
    {"i32", 1, 4, false, false},
    {"q8_0", kQuantBlock, sizeof(BlockQ8_0), true, false},
    {"q4_0", kQuantBlock, sizeof(BlockQ4_0), true, false},
};

const DTypeInfo& Info(DType dtype) { return kInfo[static_cast<std::size_t>(dtype)]; }

}  // namespace

std::string_view DTypeName(DType dtype) { return Info(dtype).name; }
std::size_t DTypeBlockElems(DType dtype) { return Info(dtype).block_elems; }
std::size_t DTypeBlockBytes(DType dtype) { return Info(dtype).block_bytes; }
bool DTypeIsQuantized(DType dtype) { return Info(dtype).quantized; }
bool DTypeIsFloating(DType dtype) { return Info(dtype).floating; }

std::size_t DTypeStorageBytes(DType dtype, std::size_t numel) {
  const DTypeInfo& i = Info(dtype);
  RML_CHECK(numel % i.block_elems == 0, "element count is not a whole number of blocks");
  return numel / i.block_elems * i.block_bytes;
}

Float16 Float16::FromFloat(float f) {
  std::uint32_t x = std::bit_cast<std::uint32_t>(f);
  const auto sign = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
  x &= 0x7fffffffu;

  if (x >= 0x7f800000u) {
    if (x == 0x7f800000u) return FromBits(sign | 0x7c00u);
    return FromBits(static_cast<std::uint16_t>(sign | 0x7e00u | ((x >> 13) & 0x3ffu)));
  }
  // 65520 and above round to infinity; 65504 is the largest finite half.
  if (x >= 0x477ff000u) return FromBits(sign | 0x7c00u);

  if (x < 0x38800000u) {
    // Result is a half subnormal (or zero): value = m * 2^(e - 150), unit 2^-24.
    if (x < 0x33000000u) return FromBits(sign);
    const std::uint32_t e = x >> 23;
    const std::uint32_t m = (x & 0x7fffffu) | 0x800000u;
    const std::uint32_t shift = 126 - e;
    std::uint32_t r = m >> shift;
    const std::uint32_t rem = m & ((1u << shift) - 1);
    const std::uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1u))) ++r;
    return FromBits(static_cast<std::uint16_t>(sign | r));
  }

  std::uint32_t r = (x - 0x38000000u) >> 13;
  const std::uint32_t rem = x & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
  return FromBits(static_cast<std::uint16_t>(sign | r));
}

float Float16::ToFloat() const {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
  std::uint32_t exp = (bits >> 10) & 0x1fu;
  std::uint32_t mant = bits & 0x3ffu;

  std::uint32_t out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 113;
      while (!(mant & 0x400u)) {
        mant <<= 1;
        --exp;
      }
      out = sign | (exp << 23) | ((mant & 0x3ffu) << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(out);
}

void HalfToFloat(const Float16* src, float* dst, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint32_t h = src[i].bits;
    // Exponent and mantissa shifted into f32 position, then multiplied by
    // 2^112 to rebias the exponent from 15 to 127; a subnormal half becomes
    // the right normal float exactly. Infinity and NaN land at 2^16 or above
    // and take the all-ones exponent, keeping their mantissa.
    const float scaled = std::bit_cast<float>((h & 0x7fffu) << 13) * 0x1p112f;
    std::uint32_t u = std::bit_cast<std::uint32_t>(scaled);
    if (scaled >= 65536.0f) u |= 0x7f800000u;
    dst[i] = std::bit_cast<float>(u | ((h & 0x8000u) << 16));
  }
}

BFloat16 BFloat16::FromFloat(float f) {
  const std::uint32_t x = std::bit_cast<std::uint32_t>(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) {
    return FromBits(static_cast<std::uint16_t>((x >> 16) | 0x40u));
  }
  const std::uint32_t rounding = 0x7fffu + ((x >> 16) & 1u);
  return FromBits(static_cast<std::uint16_t>((x + rounding) >> 16));
}

}  // namespace rml

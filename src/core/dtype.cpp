#include "rml/core/dtype.hpp"

#include "rml/core/check.hpp"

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

const DTypeInfo& info(DType dtype) { return kInfo[static_cast<std::size_t>(dtype)]; }

}  // namespace

std::string_view dtype_name(DType dtype) { return info(dtype).name; }
std::size_t dtype_block_elems(DType dtype) { return info(dtype).block_elems; }
std::size_t dtype_block_bytes(DType dtype) { return info(dtype).block_bytes; }
bool dtype_is_quantized(DType dtype) { return info(dtype).quantized; }
bool dtype_is_floating(DType dtype) { return info(dtype).floating; }

std::size_t dtype_storage_bytes(DType dtype, std::size_t numel) {
  const DTypeInfo& i = info(dtype);
  RML_CHECK(numel % i.block_elems == 0, "element count is not a whole number of blocks");
  return numel / i.block_elems * i.block_bytes;
}

Float16 Float16::from_float(float f) {
  std::uint32_t x = std::bit_cast<std::uint32_t>(f);
  const auto sign = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
  x &= 0x7fffffffu;

  if (x >= 0x7f800000u) {
    if (x == 0x7f800000u) return from_bits(sign | 0x7c00u);
    return from_bits(static_cast<std::uint16_t>(sign | 0x7e00u | ((x >> 13) & 0x3ffu)));
  }
  // 65520 and above round to infinity; 65504 is the largest finite half.
  if (x >= 0x477ff000u) return from_bits(sign | 0x7c00u);

  if (x < 0x38800000u) {
    // Result is a half subnormal (or zero): value = m * 2^(e - 150), unit 2^-24.
    if (x < 0x33000000u) return from_bits(sign);
    const std::uint32_t e = x >> 23;
    const std::uint32_t m = (x & 0x7fffffu) | 0x800000u;
    const std::uint32_t shift = 126 - e;
    std::uint32_t r = m >> shift;
    const std::uint32_t rem = m & ((1u << shift) - 1);
    const std::uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1u))) ++r;
    return from_bits(static_cast<std::uint16_t>(sign | r));
  }

  std::uint32_t r = (x - 0x38000000u) >> 13;
  const std::uint32_t rem = x & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
  return from_bits(static_cast<std::uint16_t>(sign | r));
}

float Float16::to_float() const {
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

BFloat16 BFloat16::from_float(float f) {
  const std::uint32_t x = std::bit_cast<std::uint32_t>(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) {
    return from_bits(static_cast<std::uint16_t>((x >> 16) | 0x40u));
  }
  const std::uint32_t rounding = 0x7fffu + ((x >> 16) & 1u);
  return from_bits(static_cast<std::uint16_t>((x + rounding) >> 16));
}

}  // namespace rml

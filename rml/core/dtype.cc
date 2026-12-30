#include "rml/core/dtype.h"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include <utility>

#include "rml/core/check.h"

namespace rml {

namespace {

#if defined(__x86_64__)

bool HasF16c() {
  static const bool has = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
  return has;
}

// These convert whole vectors and return how many elements they did.
__attribute__((target("avx2,f16c"))) std::size_t HalfToFloatF16c(const Float16* src, float* dst,
                                                                 std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i halves = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(halves));
  }
  return i;
}

__attribute__((target("avx2,f16c"))) std::size_t FloatToHalfF16c(const float* src, Float16* dst,
                                                                 std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                     _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
  }
  return i;
}

#endif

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
    {"f64", 1, 8, false, true},
    {"bool", 1, 1, false, false},
    {"u8", 1, 1, false, false},
    {"i16", 1, 2, false, false},
    {"i64", 1, 8, false, false},
    {"c64", 1, 8, false, false},
    {"c128", 1, 16, false, false},
};

const DTypeInfo& Info(DType dtype) { return kInfo[static_cast<std::size_t>(dtype)]; }

}  // namespace

std::string_view DTypeName(DType dtype) { return Info(dtype).name; }
std::size_t DTypeBlockElems(DType dtype) { return Info(dtype).block_elems; }
std::size_t DTypeBlockBytes(DType dtype) { return Info(dtype).block_bytes; }
bool DTypeIsQuantized(DType dtype) { return Info(dtype).quantized; }
bool DTypeIsFloating(DType dtype) { return Info(dtype).floating; }

bool DTypeIsComplex(DType dtype) { return dtype == DType::kC64 || dtype == DType::kC128; }
bool DTypeIsIntegral(DType dtype) {
  return !DTypeIsQuantized(dtype) && !DTypeIsFloating(dtype) && !DTypeIsComplex(dtype);
}

DType PromoteTypes(DType a, DType b) {
  RML_CHECK(!DTypeIsQuantized(a) && !DTypeIsQuantized(b), "quantized dtypes do not promote");
  if (a == b) return a;
  constexpr DType kOrder[] = {DType::kBool, DType::kU8,  DType::kI8,  DType::kI16,
                              DType::kI32,  DType::kI64, DType::kF16, DType::kBF16,
                              DType::kF32,  DType::kF64, DType::kC64, DType::kC128};
  const auto rank = [&](DType d) {
    std::size_t i = 0;
    while (kOrder[i] != d) ++i;
    return i;
  };
  if (rank(a) > rank(b)) std::swap(a, b);
  if (a == DType::kU8 && b == DType::kI8) return DType::kI16;
  if (a == DType::kF16 && b == DType::kBF16) return DType::kF32;
  if (a == DType::kF64 && b == DType::kC64) return DType::kC128;
  return b;
}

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
  std::size_t i = 0;
#if defined(__x86_64__)
  if (HasF16c()) i = HalfToFloatF16c(src, dst, n);
#endif
  for (; i < n; ++i) {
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

void FloatToHalf(const float* src, Float16* dst, std::size_t n) {
  std::size_t i = 0;
#if defined(__x86_64__)
  if (HasF16c()) i = FloatToHalfF16c(src, dst, n);
#endif
  for (; i < n; ++i) dst[i] = Float16::FromFloat(src[i]);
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

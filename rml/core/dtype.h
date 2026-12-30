#ifndef RML_CORE_DTYPE_H_
#define RML_CORE_DTYPE_H_

// Element types and their storage layouts.
// https://rayaq.ca/ml-models/tensors-and-shapes
// https://rayaq.ca/ml-models/mixed-precision
// https://rayaq.ca/ml-models/quantization
//
// Quantized types are stored in blocks of 32 elements that share one f16
// scale. The block layouts match GGUF's Q8_0 and Q4_0 byte for byte so GGUF
// tensors can be used in place from an mmap.

#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace rml {

enum class DType : std::uint8_t {
  kF32,
  kF16,
  kBF16,
  kI8,
  kI32,
  kQ8_0,
  kQ4_0,
  kF64,
  kBool,
  kU8,
  kI16,
  kI64,
  kC64,   // std::complex<float>
  kC128,  // std::complex<double>
};

std::string_view DTypeName(DType dtype);

// Elements per storage block: 1 for plain types, 32 for block-quantized ones.
std::size_t DTypeBlockElems(DType dtype);
std::size_t DTypeBlockBytes(DType dtype);
bool DTypeIsQuantized(DType dtype);
bool DTypeIsFloating(DType dtype);
bool DTypeIsComplex(DType dtype);
// bool, or a signed or unsigned integer type.
bool DTypeIsIntegral(DType dtype);

// The smallest plain dtype that holds the values of both, by PyTorch's rules:
// bool, then integers, then floating point, then complex; an integer never
// widens a floating-point type, and f16 with bf16 gives f32.
DType PromoteTypes(DType a, DType b);

// Bytes needed for `numel` elements. RML_CHECKs that numel is a whole number
// of blocks.
std::size_t DTypeStorageBytes(DType dtype, std::size_t numel);

// IEEE 754 binary16. Conversion from f32 rounds to nearest, ties to even, and
// produces subnormals, infinities and quiet NaNs like hardware does.
struct Float16 {
  std::uint16_t bits = 0;

  static constexpr Float16 FromBits(std::uint16_t b) { return Float16{b}; }
  static Float16 FromFloat(float f);
  float ToFloat() const;
};

// bfloat16: the top 16 bits of an f32, rounded to nearest even.
struct BFloat16 {
  std::uint16_t bits = 0;

  static constexpr BFloat16 FromBits(std::uint16_t b) { return BFloat16{b}; }
  static BFloat16 FromFloat(float f);
  float ToFloat() const { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16); }
};

// dst[i] = src[i].ToFloat() for n elements, exactly, except that a signaling
// NaN may come out quiet. Uses F16C where the CPU has it (attention reads an
// f16 KV cache through this).
void HalfToFloat(const Float16* src, float* dst, std::size_t n);

// dst[i] = Float16::FromFloat(src[i]) for n elements; a NaN stays a NaN.
void FloatToHalf(const float* src, Float16* dst, std::size_t n);

inline constexpr std::size_t kQuantBlock = 32;

// x[i] = d * qs[i]
struct BlockQ8_0 {
  Float16 d;
  std::int8_t qs[kQuantBlock];
};

// x[i]      = d * ((qs[i] & 0xF) - 8)   for i in [0, 16)
// x[i + 16] = d * ((qs[i] >> 4) - 8)
struct BlockQ4_0 {
  Float16 d;
  std::uint8_t qs[kQuantBlock / 2];
};

static_assert(sizeof(Float16) == 2 && sizeof(BFloat16) == 2);
static_assert(sizeof(BlockQ8_0) == 34);
static_assert(sizeof(BlockQ4_0) == 18);

template <class T>
struct DTypeOf;
template <>
struct DTypeOf<float> {
  static constexpr DType value = DType::kF32;
};
template <>
struct DTypeOf<Float16> {
  static constexpr DType value = DType::kF16;
};
template <>
struct DTypeOf<BFloat16> {
  static constexpr DType value = DType::kBF16;
};
template <>
struct DTypeOf<std::int8_t> {
  static constexpr DType value = DType::kI8;
};
template <>
struct DTypeOf<std::int32_t> {
  static constexpr DType value = DType::kI32;
};
template <>
struct DTypeOf<double> {
  static constexpr DType value = DType::kF64;
};
template <>
struct DTypeOf<bool> {
  static constexpr DType value = DType::kBool;
};
template <>
struct DTypeOf<std::uint8_t> {
  static constexpr DType value = DType::kU8;
};
template <>
struct DTypeOf<std::int16_t> {
  static constexpr DType value = DType::kI16;
};
template <>
struct DTypeOf<std::int64_t> {
  static constexpr DType value = DType::kI64;
};
template <>
struct DTypeOf<std::complex<float>> {
  static constexpr DType value = DType::kC64;
};
template <>
struct DTypeOf<std::complex<double>> {
  static constexpr DType value = DType::kC128;
};
template <class T>
inline constexpr DType kDTypeOf = DTypeOf<T>::value;

}  // namespace rml

#endif  // RML_CORE_DTYPE_H_

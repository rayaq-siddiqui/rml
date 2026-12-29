#include "rml/quant/dequantize.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <type_traits>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/quant/blocks.h"
#include "rml/quant/dot_x86.h"
#include "rml/quant/ggml_type.h"

namespace rml::quant {
namespace {

constexpr std::size_t kHalf = kQuantBlock / 2;

void Q4_0(const BlockQ4_0& b, float* y) {
  const float d = b.d.ToFloat();
  for (std::size_t j = 0; j < kHalf; ++j) {
    y[j] = d * static_cast<float>((b.qs[j] & 0xF) - 8);
    y[j + kHalf] = d * static_cast<float>((b.qs[j] >> 4) - 8);
  }
}

void Q4_1(const BlockQ4_1& b, float* y) {
  const float d = b.d.ToFloat();
  const float m = b.m.ToFloat();
  for (std::size_t j = 0; j < kHalf; ++j) {
    y[j] = d * static_cast<float>(b.qs[j] & 0xF) + m;
    y[j + kHalf] = d * static_cast<float>(b.qs[j] >> 4) + m;
  }
}

// The fifth bits of elements j and j + 16, moved to bit 4.
std::uint32_t HighBit(const std::uint8_t (&qh)[4], std::size_t j) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, qh, sizeof(bits));
  return ((bits >> j) & 1u) << 4;
}

void Q5_0(const BlockQ5_0& b, float* y) {
  const float d = b.d.ToFloat();
  for (std::size_t j = 0; j < kHalf; ++j) {
    const auto lo = static_cast<int>((b.qs[j] & 0xFu) | HighBit(b.qh, j));
    const auto hi = static_cast<int>((b.qs[j] >> 4) | HighBit(b.qh, j + kHalf));
    y[j] = d * static_cast<float>(lo - 16);
    y[j + kHalf] = d * static_cast<float>(hi - 16);
  }
}

void Q5_1(const BlockQ5_1& b, float* y) {
  const float d = b.d.ToFloat();
  const float m = b.m.ToFloat();
  for (std::size_t j = 0; j < kHalf; ++j) {
    y[j] = d * static_cast<float>((b.qs[j] & 0xFu) | HighBit(b.qh, j)) + m;
    y[j + kHalf] = d * static_cast<float>((b.qs[j] >> 4) | HighBit(b.qh, j + kHalf)) + m;
  }
}

void Q8_0(const BlockQ8_0& b, float* y) {
  const float d = b.d.ToFloat();
  for (std::size_t j = 0; j < kQuantBlock; ++j) y[j] = d * static_cast<float>(b.qs[j]);
}

void Q8_1(const BlockQ8_1& b, float* y) {
  const float d = b.d.ToFloat();
  for (std::size_t j = 0; j < kQuantBlock; ++j) y[j] = d * static_cast<float>(b.qs[j]);
}

// Q2_K and Q3_K pack four 2-bit values per byte: within each 128-element
// half, byte l of the 32-byte group holds elements l, l + 32, l + 64, l + 96
// in bit pairs 0-1, 2-3, 4-5, 6-7.
int TwoBits(const std::uint8_t* qs, std::size_t i) {
  const std::size_t half = i / 128;
  const std::size_t within = i % 128;
  const std::size_t shift = 2 * (within / 32);
  return (qs[half * 32 + within % 32] >> shift) & 3;
}

void Q2_K(const BlockQ2_K& b, float* y) {
  const float d = b.d.ToFloat();
  const float dmin = b.dmin.ToFloat();
  for (std::size_t i = 0; i < kSuperBlock; ++i) {
    const std::uint8_t sm = b.scales[i / 16];
    y[i] = d * static_cast<float>(sm & 0xF) * static_cast<float>(TwoBits(b.qs, i)) -
           dmin * static_cast<float>(sm >> 4);
  }
}

// Scale j: the low four bits are a nibble of bytes 0-7 (low nibbles for
// j < 8, high nibbles after), the high two bits come from bytes 8-11.
int Q3Scale(const std::uint8_t (&s)[12], std::size_t j) {
  const int low = j < 8 ? s[j] & 0xF : s[j - 8] >> 4;
  const int high = (s[8 + j % 4] >> (2 * (j / 4))) & 3;
  return (low | (high << 4)) - 32;
}

void Q3_K(const BlockQ3_K& b, float* y) {
  const float d = b.d.ToFloat();
  for (std::size_t i = 0; i < kSuperBlock; ++i) {
    // hmask byte i % 32 holds the third bit of elements i % 32 + 32 k in bit k.
    const bool high = ((b.hmask[i % 32] >> (i / 32)) & 1) != 0;
    const int q = TwoBits(b.qs, i) - (high ? 0 : 4);
    y[i] = d * static_cast<float>(Q3Scale(b.scales, i / 16)) * static_cast<float>(q);
  }
}

// Q4_K and Q5_K pack eight 6-bit (scale, min) pairs into 12 bytes: pairs 0-3
// sit in the low six bits of bytes 0-3 and 4-7; pairs 4-7 take their low
// nibbles from bytes 8-11 and their top two bits from the spare bits of
// bytes 0-7.
void ScaleMin(const std::uint8_t (&s)[12], std::size_t j, int& scale, int& min) {
  if (j < 4) {
    scale = s[j] & 63;
    min = s[j + 4] & 63;
  } else {
    scale = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
    min = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
  }
}

// Q4_K and Q5_K store each 64-element chunk as 32 bytes: low nibbles are the
// first sub-block of 32, high nibbles the second.
int Nibble(const std::uint8_t* qs, std::size_t i) {
  const std::uint8_t byte = qs[(i / 64) * 32 + i % 32];
  return (i % 64) < 32 ? byte & 0xF : byte >> 4;
}

void Q4_K(const BlockQ4_K& b, float* y) {
  const float d = b.d.ToFloat();
  const float dmin = b.dmin.ToFloat();
  for (std::size_t i = 0; i < kSuperBlock; ++i) {
    int scale = 0;
    int min = 0;
    ScaleMin(b.scales, i / 32, scale, min);
    y[i] = d * static_cast<float>(scale) * static_cast<float>(Nibble(b.qs, i)) -
           dmin * static_cast<float>(min);
  }
}

void Q5_K(const BlockQ5_K& b, float* y) {
  const float d = b.d.ToFloat();
  const float dmin = b.dmin.ToFloat();
  for (std::size_t i = 0; i < kSuperBlock; ++i) {
    int scale = 0;
    int min = 0;
    ScaleMin(b.scales, i / 32, scale, min);
    // qh byte i % 32 holds the fifth bit of element i % 32 + 32 k in bit k.
    const int high = (b.qh[i % 32] >> (i / 32)) & 1;
    const int q = Nibble(b.qs, i) | (high << 4);
    y[i] = d * static_cast<float>(scale) * static_cast<float>(q) - dmin * static_cast<float>(min);
  }
}

void Q6_K(const BlockQ6_K& b, float* y) {
  const float d = b.d.ToFloat();
  for (std::size_t i = 0; i < kSuperBlock; ++i) {
    // Each 128-element half uses 64 ql bytes and 32 qh bytes. Its four
    // quarters take, in order, the low nibbles of ql bytes 0-31 and 32-63,
    // then the high nibbles of the same bytes; quarter k's top two bits are
    // bit pair k of qh.
    const std::size_t half = i / 128;
    const std::size_t quarter = (i % 128) / 32;
    const std::size_t l = i % 32;
    const std::uint8_t ql = b.ql[half * 64 + l + (quarter % 2) * 32];
    const int low = quarter < 2 ? ql & 0xF : ql >> 4;
    const int high = (b.qh[half * 32 + l] >> (2 * quarter)) & 3;
    const int q = (low | (high << 4)) - 32;
    y[i] = d * static_cast<float>(b.scales[i / 16]) * static_cast<float>(q);
  }
}

void Q8_K(const BlockQ8_K& b, float* y) {
  for (std::size_t i = 0; i < kSuperBlock; ++i) y[i] = b.d * static_cast<float>(b.qs[i]);
}

// Copies each block out of the (possibly unaligned) source before decoding.
template <class Block, void (*Decode)(const Block&, float*)>
void DecodeBlocks(std::span<const std::byte> src, std::span<float> dst, std::size_t elems) {
  Block block;
  for (std::size_t b = 0; b * elems < dst.size(); ++b) {
    std::memcpy(&block, src.data() + b * sizeof(Block), sizeof(Block));
    Decode(block, dst.data() + b * elems);
  }
}

template <class T>
void DecodeScalars(std::span<const std::byte> src, std::span<float> dst) {
  for (std::size_t i = 0; i < dst.size(); ++i) {
    T v;
    std::memcpy(&v, src.data() + i * sizeof(T), sizeof(T));
    if constexpr (std::is_same_v<T, float>) {
      dst[i] = v;
    } else {
      dst[i] = v.ToFloat();
    }
  }
}

}  // namespace

Status DequantizeRow(GgmlType type, std::span<const std::byte> src, std::span<float> dst) {
  const std::size_t elems = GgmlBlockElems(type);
  if (elems == 0) return InvalidArgumentError("unknown ggml type");
  if (dst.size() % elems != 0 || src.size() != dst.size() / elems * GgmlBlockBytes(type)) {
    return InvalidArgumentError("source holds " + std::to_string(src.size()) + " bytes, not " +
                                std::to_string(dst.size()) + " " + std::string(GgmlTypeName(type)) +
                                " elements");
  }
  switch (type) {
    case GgmlType::kF32:
      DecodeScalars<float>(src, dst);
      break;
    case GgmlType::kF16:
      DecodeScalars<Float16>(src, dst);
      break;
    case GgmlType::kBF16:
      DecodeScalars<BFloat16>(src, dst);
      break;
    case GgmlType::kQ4_0:
      DecodeBlocks<BlockQ4_0, Q4_0>(src, dst, elems);
      break;
    case GgmlType::kQ4_1:
      DecodeBlocks<BlockQ4_1, Q4_1>(src, dst, elems);
      break;
    case GgmlType::kQ5_0:
      DecodeBlocks<BlockQ5_0, Q5_0>(src, dst, elems);
      break;
    case GgmlType::kQ5_1:
      DecodeBlocks<BlockQ5_1, Q5_1>(src, dst, elems);
      break;
    case GgmlType::kQ8_0:
      DecodeBlocks<BlockQ8_0, Q8_0>(src, dst, elems);
      break;
    case GgmlType::kQ8_1:
      DecodeBlocks<BlockQ8_1, Q8_1>(src, dst, elems);
      break;
    case GgmlType::kQ2_K:
      DecodeBlocks<BlockQ2_K, Q2_K>(src, dst, elems);
      break;
    case GgmlType::kQ3_K:
      DecodeBlocks<BlockQ3_K, Q3_K>(src, dst, elems);
      break;
    case GgmlType::kQ4_K:
      DecodeBlocks<BlockQ4_K, Q4_K>(src, dst, elems);
      break;
    case GgmlType::kQ5_K:
      DecodeBlocks<BlockQ5_K, Q5_K>(src, dst, elems);
      break;
    case GgmlType::kQ6_K:
      DecodeBlocks<BlockQ6_K, Q6_K>(src, dst, elems);
      break;
    case GgmlType::kQ8_K:
      DecodeBlocks<BlockQ8_K, Q8_K>(src, dst, elems);
      break;
    case GgmlType::kI8:
    case GgmlType::kI16:
    case GgmlType::kI32:
    case GgmlType::kI64:
    case GgmlType::kF64:
      return UnsupportedError("cannot dequantize " + std::string(GgmlTypeName(type)));
  }
  return OkStatus();
}

Expected<Tensor> Dequantize(GgmlType type, std::span<const std::byte> src, const Shape& shape) {
  RML_ASSIGN_OR_RETURN(Tensor out, Tensor::TryEmpty(shape));
  RML_RETURN_IF_ERROR(DequantizeRow(
      type, src, std::span<float>(out.data<float>(), static_cast<std::size_t>(out.numel()))));
  return out;
}

void QuantizeRowQ8_0(std::span<const float> src, std::span<BlockQ8_0> dst) {
  RML_CHECK(src.size() == dst.size() * kQuantBlock, "Q8_0 size mismatch");
  if (internal::BestX86Isa() != internal::X86Isa::kNone) {
    internal::QuantizeRowQ8_0Avx2(src, dst);
    return;
  }
  for (std::size_t b = 0; b < dst.size(); ++b) {
    const float* x = src.data() + b * kQuantBlock;
    float amax = 0;
    for (std::size_t j = 0; j < kQuantBlock; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    const float id = d != 0 ? 1.0f / d : 0.0f;
    dst[b].d = Float16::FromFloat(d);
    for (std::size_t j = 0; j < kQuantBlock; ++j) {
      dst[b].qs[j] = static_cast<std::int8_t>(std::lround(x[j] * id));
    }
  }
}

void QuantizeRowQ4_0(std::span<const float> src, std::span<BlockQ4_0> dst) {
  RML_CHECK(src.size() == dst.size() * kQuantBlock, "Q4_0 size mismatch");
  for (std::size_t b = 0; b < dst.size(); ++b) {
    const float* x = src.data() + b * kQuantBlock;
    float amax = 0;
    float extreme = 0;
    for (std::size_t j = 0; j < kQuantBlock; ++j) {
      if (std::fabs(x[j]) > amax) {
        amax = std::fabs(x[j]);
        extreme = x[j];
      }
    }
    const float d = extreme / -8.0f;
    const float id = d != 0 ? 1.0f / d : 0.0f;
    dst[b].d = Float16::FromFloat(d);
    for (std::size_t j = 0; j < kHalf; ++j) {
      const auto lo = std::min(15, static_cast<int>(x[j] * id + 8.5f));
      const auto hi = std::min(15, static_cast<int>(x[j + kHalf] * id + 8.5f));
      dst[b].qs[j] = static_cast<std::uint8_t>(lo | (hi << 4));
    }
  }
}

namespace {

[[gnu::always_inline]] inline void RequantizeBlocks(const BlockQ8_0* src, BlockQ4_0* dst,
                                                    std::size_t blocks) {
  for (std::size_t b = 0; b < blocks; ++b) {
    std::int8_t low = 0;
    std::int8_t high = 0;
    for (std::size_t j = 0; j < kQuantBlock; ++j) {
      low = std::min(low, src[b].qs[j]);
      high = std::max(high, src[b].qs[j]);
    }
    const int extreme = -low > high ? low : high;
    const float scale = extreme != 0 ? -8.0f / static_cast<float>(extreme) : 0.0f;
    std::uint8_t q[kQuantBlock];
    for (std::size_t j = 0; j < kQuantBlock; ++j) {
      const auto rounded = static_cast<int>(static_cast<float>(src[b].qs[j]) * scale + 8.5f);
      q[j] = static_cast<std::uint8_t>(std::min(15, rounded));
    }
    dst[b].d = Float16::FromFloat(src[b].d.ToFloat() * static_cast<float>(extreme) / -8.0f);
    for (std::size_t j = 0; j < kHalf; ++j) {
      dst[b].qs[j] = static_cast<std::uint8_t>(q[j] | (q[j + kHalf] << 4));
    }
  }
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma"))) void RequantizeBlocksAvx2(const BlockQ8_0* src, BlockQ4_0* dst,
                                                              std::size_t blocks) {
  RequantizeBlocks(src, dst, blocks);
}
#endif

}  // namespace

namespace {

// One 256-element block. Sums are of integers, which the compiler may reorder
// into vectors.
__attribute__((always_inline)) inline void RequantizeSuperBlock(const BlockQ8_0* from,
                                                                BlockQ4_K& to) {
  constexpr std::size_t kSubBlocks = kSuperBlock / kQuantBlock;
  constexpr auto kCount = static_cast<float>(kQuantBlock);
  float scale[kSubBlocks];
  float low[kSubBlocks];  // What q = 0 stands for, negated: at least 0.
  float max_scale = 0.0f;
  float max_low = 0.0f;
  for (std::size_t j = 0; j < kSubBlocks; ++j) {
    const std::int8_t* x = from[j].qs;
    std::int8_t min = 0;
    std::int8_t max = 0;
    for (std::size_t i = 0; i < kQuantBlock; ++i) {
      min = std::min(min, x[i]);
      max = std::max(max, x[i]);
    }
    float slope = static_cast<float>(max - min) / 15.0f;
    float at_zero = min;
    if (max > min) {
      // The line through the rounded values, by least squares.
      const float inverse = 1.0f / slope;
      std::int32_t q[kQuantBlock];
      std::int32_t sq = 0;
      std::int32_t sqq = 0;
      std::int32_t sx = 0;
      std::int32_t sqx = 0;
      for (std::size_t i = 0; i < kQuantBlock; ++i) {
        q[i] = static_cast<std::int32_t>(static_cast<float>(x[i] - min) * inverse + 0.5f);
      }
      for (std::size_t i = 0; i < kQuantBlock; ++i) {
        sq += q[i];
        sqq += q[i] * q[i];
        sx += x[i];
        sqx += q[i] * x[i];
      }
      constexpr auto kInt = static_cast<std::int32_t>(kQuantBlock);
      const float fit =
          static_cast<float>(kInt * sqx - sq * sx) / static_cast<float>(kInt * sqq - sq * sq);
      const float start = (static_cast<float>(sx) - fit * static_cast<float>(sq)) / kCount;
      if (fit > 0.0f && start <= 0.0f) {
        slope = fit;
        at_zero = start;
      }
    }
    const float d = from[j].d.ToFloat();
    scale[j] = d * slope;
    low[j] = -d * at_zero;
    max_scale = std::max(max_scale, scale[j]);
    max_low = std::max(max_low, low[j]);
  }
  constexpr float kMaxFactor = 63.0f;
  to.d = Float16::FromFloat(max_scale / kMaxFactor);
  to.dmin = Float16::FromFloat(max_low / kMaxFactor);
  const float d = to.d.ToFloat();
  const float dmin = to.dmin.ToFloat();
  unsigned scales[kSubBlocks];
  unsigned mins[kSubBlocks];
  std::uint8_t q[kSubBlocks][kQuantBlock];
  for (std::size_t j = 0; j < kSubBlocks; ++j) {
    const auto factor = [&](float value, float unit) {
      return unit > 0.0f ? static_cast<unsigned>(std::min(kMaxFactor, value / unit + 0.5f)) : 0U;
    };
    scales[j] = factor(scale[j], d);
    mins[j] = factor(low[j], dmin);
    const float step = d * static_cast<float>(scales[j]);
    const float inverse = step > 0.0f ? 1.0f / step : 0.0f;
    const float shift = dmin * static_cast<float>(mins[j]) * inverse + 0.5f;
    const float ratio = from[j].d.ToFloat() * inverse;
    for (std::size_t i = 0; i < kQuantBlock; ++i) {
      const int level = static_cast<int>(static_cast<float>(from[j].qs[i]) * ratio + shift);
      q[j][i] = static_cast<std::uint8_t>(std::clamp(level, 0, 15));
    }
  }
  for (std::size_t j = 0; j < 4; ++j) {
    to.scales[j] = static_cast<std::uint8_t>(scales[j] | (scales[j + 4] >> 4) << 6);
    to.scales[j + 4] = static_cast<std::uint8_t>(mins[j] | (mins[j + 4] >> 4) << 6);
    to.scales[j + 8] = static_cast<std::uint8_t>((scales[j + 4] & 15) | (mins[j + 4] & 15) << 4);
    for (std::size_t i = 0; i < kQuantBlock; ++i) {
      to.qs[kQuantBlock * j + i] = static_cast<std::uint8_t>(q[2 * j][i] | q[2 * j + 1][i] << 4);
    }
  }
}

__attribute__((always_inline)) inline void RequantizeSuperBlocks(const BlockQ8_0* from,
                                                                 BlockQ4_K* to,
                                                                 std::size_t blocks) {
  for (std::size_t b = 0; b < blocks; ++b) {
    RequantizeSuperBlock(from + b * (kSuperBlock / kQuantBlock), to[b]);
  }
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma,f16c"))) void RequantizeSuperBlocksAvx2(const BlockQ8_0* from,
                                                                        BlockQ4_K* to,
                                                                        std::size_t blocks) {
  RequantizeSuperBlocks(from, to, blocks);
}
#endif

}  // namespace

void RequantizeQ8_0ToQ4_K(std::span<const std::byte> src, std::span<std::byte> dst) {
  const std::size_t blocks = dst.size() / sizeof(BlockQ4_K);
  RML_CHECK(dst.size() == blocks * sizeof(BlockQ4_K) &&
                src.size() == blocks * (kSuperBlock / kQuantBlock) * sizeof(BlockQ8_0),
            "requantize size mismatch");
  const auto* from = reinterpret_cast<const BlockQ8_0*>(src.data());
  auto* to = reinterpret_cast<BlockQ4_K*>(dst.data());
#if defined(__x86_64__)
  if (internal::BestX86Isa() != internal::X86Isa::kNone) {
    RequantizeSuperBlocksAvx2(from, to, blocks);
    return;
  }
#endif
  RequantizeSuperBlocks(from, to, blocks);
}

void RequantizeQ8_0ToQ4_0(std::span<const std::byte> src, std::span<std::byte> dst) {
  const std::size_t blocks = src.size() / sizeof(BlockQ8_0);
  RML_CHECK(src.size() == blocks * sizeof(BlockQ8_0) && dst.size() == blocks * sizeof(BlockQ4_0),
            "requantize size mismatch");
  const auto* from = reinterpret_cast<const BlockQ8_0*>(src.data());
  auto* to = reinterpret_cast<BlockQ4_0*>(dst.data());
#if defined(__x86_64__)
  if (internal::BestX86Isa() != internal::X86Isa::kNone) {
    RequantizeBlocksAvx2(from, to, blocks);
    return;
  }
#endif
  RequantizeBlocks(from, to, blocks);
}

}  // namespace rml::quant

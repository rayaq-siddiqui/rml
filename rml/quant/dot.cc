#include "rml/quant/dot.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/quant/blocks.h"
#include "rml/quant/dequantize.h"
#include "rml/quant/dot_x86.h"
#include "rml/quant/ggml_type.h"

namespace rml::quant {
namespace {

// The float side of every block, shared by the kernels and the references so
// the two can differ only in how they reach the int32 sums.
inline float LegacyBlock(Float16 wd, Float16 xd, std::int32_t sumi) {
  return wd.ToFloat() * xd.ToFloat() * static_cast<float>(sumi);
}

inline float KBlockWithMin(float xd, Float16 d, Float16 dmin, std::int32_t sumi,
                           std::int32_t summs) {
  return xd * (d.ToFloat() * static_cast<float>(sumi) - dmin.ToFloat() * static_cast<float>(summs));
}

inline float KBlock(float xd, Float16 d, std::int32_t sumi) {
  return xd * d.ToFloat() * static_cast<float>(sumi);
}

template <class Block>
const Block* Blocks(const std::byte* p) {
  RML_DCHECK(reinterpret_cast<std::uintptr_t>(p) % alignof(Block) == 0, "misaligned blocks");
  return reinterpret_cast<const Block*>(p);
}

// Q4_K and Q5_K: pairs 0-3 sit in the low six bits of bytes 0-3 (scales) and
// 4-7 (mins); pairs 4-7 take their low nibbles from bytes 8-11 and their top
// two bits from the spare bits of bytes 0-7.
void ScaleMin(const std::uint8_t (&s)[12], int j, int& scale, int& min) {
  if (j < 4) {
    scale = s[j] & 63;
    min = s[j + 4] & 63;
  } else {
    scale = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
    min = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
  }
}

// ---- Optimized kernels --------------------------------------------------
//
// Each kernel unpacks a block's weights into a small int8 array in element
// order, then takes int8 x int8 -> int32 dot products over 16 or 32 lanes.
// Unpacking is a few shifts and masks per byte, which the compiler turns into
// vector code; the dot product is the hot loop. On Apple Silicon (ARMv8.4
// dotprod) it is `sdot`: one instruction multiplies 16 int8 pairs and adds
// each group of four into an int32 lane, so a 32-element block is two
// instructions and a horizontal add. x86-64 CPUs with AVX2 or AVX-512 VNNI use
// the kernels in dot_x86.cc instead. Elsewhere it is a plain widening loop,
// which x86-64's baseline SSE2 vectorizes with pmaddwd on int16.

template <int N>
inline std::int32_t DotI8(const std::int8_t* a, const std::int8_t* b) {
  static_assert(N % 16 == 0);
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
  int32x4_t acc = vdupq_n_s32(0);
  for (int i = 0; i < N; i += 16) {
    acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
  }
  return vaddvq_s32(acc);
#else
  std::int32_t sum = 0;
  for (int i = 0; i < N; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
#endif
}

float DotQ8_0(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const BlockQ8_0* wb = Blocks<BlockQ8_0>(w);
  const BlockQ8_0* xb = Blocks<BlockQ8_0>(x);
  float sum = 0.0f;
  for (std::int64_t b = 0; b < nb; ++b) {
    sum += LegacyBlock(wb[b].d, xb[b].d, DotI8<kQuantBlock>(wb[b].qs, xb[b].qs));
  }
  return sum;
}

float DotQ4_0(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const BlockQ4_0* wb = Blocks<BlockQ4_0>(w);
  const BlockQ8_0* xb = Blocks<BlockQ8_0>(x);
  float sum = 0.0f;
  alignas(16) std::int8_t q[kQuantBlock];
  for (std::int64_t b = 0; b < nb; ++b) {
    for (int l = 0; l < 16; ++l) {
      q[l] = static_cast<std::int8_t>((wb[b].qs[l] & 0xF) - 8);
      q[l + 16] = static_cast<std::int8_t>((wb[b].qs[l] >> 4) - 8);
    }
    sum += LegacyBlock(wb[b].d, xb[b].d, DotI8<kQuantBlock>(q, xb[b].qs));
  }
  return sum;
}

// Each 64-element chunk is 32 bytes: low nibbles are its first 32 elements,
// high nibbles its second.
void UnpackNibbles(const std::uint8_t* qs, std::int8_t* q) {
  for (int c = 0; c < 4; ++c) {
    for (int l = 0; l < 32; ++l) {
      q[c * 64 + l] = static_cast<std::int8_t>(qs[c * 32 + l] & 0xF);
      q[c * 64 + 32 + l] = static_cast<std::int8_t>(qs[c * 32 + l] >> 4);
    }
  }
}

template <class Block>
float SumWithMins(const Block& w, const BlockQ8_K& x, const std::int8_t* q) {
  std::int32_t sumi = 0;
  std::int32_t summs = 0;
  for (int j = 0; j < 8; ++j) {
    int scale = 0;
    int min = 0;
    ScaleMin(w.scales, j, scale, min);
    sumi += scale * DotI8<32>(q + 32 * j, x.qs + 32 * j);
    summs += min * (x.bsums[2 * j] + x.bsums[2 * j + 1]);
  }
  return KBlockWithMin(x.d, w.d, w.dmin, sumi, summs);
}

float DotQ4_K(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const BlockQ4_K* wb = Blocks<BlockQ4_K>(w);
  const BlockQ8_K* xb = Blocks<BlockQ8_K>(x);
  float sum = 0.0f;
  alignas(16) std::int8_t q[kSuperBlock];
  for (std::int64_t b = 0; b < nb; ++b) {
    UnpackNibbles(wb[b].qs, q);
    sum += SumWithMins(wb[b], xb[b], q);
  }
  return sum;
}

float DotQ5_K(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const BlockQ5_K* wb = Blocks<BlockQ5_K>(w);
  const BlockQ8_K* xb = Blocks<BlockQ8_K>(x);
  float sum = 0.0f;
  alignas(16) std::int8_t q[kSuperBlock];
  for (std::int64_t b = 0; b < nb; ++b) {
    UnpackNibbles(wb[b].qs, q);
    // Bit k of qh byte l is the fifth bit of element 32 k + l.
    for (int k = 0; k < 8; ++k) {
      for (int l = 0; l < 32; ++l) {
        q[32 * k + l] = static_cast<std::int8_t>(q[32 * k + l] | (((wb[b].qh[l] >> k) & 1) << 4));
      }
    }
    sum += SumWithMins(wb[b], xb[b], q);
  }
  return sum;
}

float DotQ6_K(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const BlockQ6_K* wb = Blocks<BlockQ6_K>(w);
  const BlockQ8_K* xb = Blocks<BlockQ8_K>(x);
  float sum = 0.0f;
  alignas(16) std::int8_t q[kSuperBlock];
  for (std::int64_t b = 0; b < nb; ++b) {
    const BlockQ6_K& wq = wb[b];
    // Each 128-element half: quarters 0 and 1 take the low nibbles of ql
    // bytes 0-31 and 32-63, quarters 2 and 3 their high nibbles; quarter k's
    // top two bits are bit pair k of the half's qh bytes.
    for (int half = 0; half < 2; ++half) {
      const std::uint8_t* ql = wq.ql + 64 * half;
      const std::uint8_t* qh = wq.qh + 32 * half;
      std::int8_t* out = q + 128 * half;
      for (int l = 0; l < 32; ++l) {
        out[l] = static_cast<std::int8_t>(((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32);
        out[l + 32] =
            static_cast<std::int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
        out[l + 64] = static_cast<std::int8_t>(((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
        out[l + 96] =
            static_cast<std::int8_t>(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
      }
    }
    std::int32_t sumi = 0;
    for (int s = 0; s < 16; ++s) {
      sumi += wq.scales[s] * DotI8<16>(q + 16 * s, xb[b].qs + 16 * s);
    }
    sum += KBlock(xb[b].d, wq.d, sumi);
  }
  return sum;
}

// ---- References ----------------------------------------------------------

int RefQ4_0(const BlockQ4_0& b, int i) { return (i < 16 ? b.qs[i] & 0xF : b.qs[i - 16] >> 4) - 8; }

int RefNibble(const std::uint8_t* qs, int i) {
  const std::uint8_t byte = qs[(i / 64) * 32 + i % 32];
  return (i % 64) < 32 ? byte & 0xF : byte >> 4;
}

int RefQ6_K(const BlockQ6_K& b, int i) {
  const int half = i / 128;
  const int quarter = (i % 128) / 32;
  const int l = i % 32;
  const std::uint8_t ql = b.ql[half * 64 + l + (quarter % 2) * 32];
  const int low = quarter < 2 ? ql & 0xF : ql >> 4;
  const int high = (b.qh[half * 32 + l] >> (2 * quarter)) & 3;
  return (low | (high << 4)) - 32;
}

float RefQ8_0(const std::byte* w, const std::byte* x, std::int64_t nb) {
  float sum = 0.0f;
  for (std::int64_t b = 0; b < nb; ++b) {
    const BlockQ8_0& wb = Blocks<BlockQ8_0>(w)[b];
    const BlockQ8_0& xb = Blocks<BlockQ8_0>(x)[b];
    std::int32_t sumi = 0;
    for (std::size_t i = 0; i < kQuantBlock; ++i) sumi += wb.qs[i] * xb.qs[i];
    sum += LegacyBlock(wb.d, xb.d, sumi);
  }
  return sum;
}

float RefQ4_0(const std::byte* w, const std::byte* x, std::int64_t nb) {
  float sum = 0.0f;
  for (std::int64_t b = 0; b < nb; ++b) {
    const BlockQ4_0& wb = Blocks<BlockQ4_0>(w)[b];
    const BlockQ8_0& xb = Blocks<BlockQ8_0>(x)[b];
    std::int32_t sumi = 0;
    for (int i = 0; i < 32; ++i) sumi += RefQ4_0(wb, i) * xb.qs[i];
    sum += LegacyBlock(wb.d, xb.d, sumi);
  }
  return sum;
}

// x = d * scale * q - dmin * min, so the block's dot product is
// d * sum(scale * q * a) - dmin * sum(min * a), both exact in int32.
template <class Block, int (*Quant)(const Block&, int)>
float RefWithMins(const std::byte* w, const std::byte* x, std::int64_t nb) {
  float sum = 0.0f;
  for (std::int64_t b = 0; b < nb; ++b) {
    const Block& wb = Blocks<Block>(w)[b];
    const BlockQ8_K& xb = Blocks<BlockQ8_K>(x)[b];
    std::int32_t sumi = 0;
    std::int32_t summs = 0;
    for (int i = 0; i < 256; ++i) {
      int scale = 0;
      int min = 0;
      ScaleMin(wb.scales, i / 32, scale, min);
      sumi += scale * Quant(wb, i) * xb.qs[i];
      summs += min * xb.qs[i];
    }
    sum += KBlockWithMin(xb.d, wb.d, wb.dmin, sumi, summs);
  }
  return sum;
}

int RefQ4_K(const BlockQ4_K& b, int i) { return RefNibble(b.qs, i); }

int RefQ5_K(const BlockQ5_K& b, int i) {
  return RefNibble(b.qs, i) | (((b.qh[i % 32] >> (i / 32)) & 1) << 4);
}

float RefQ6_K(const std::byte* w, const std::byte* x, std::int64_t nb) {
  float sum = 0.0f;
  for (std::int64_t b = 0; b < nb; ++b) {
    const BlockQ6_K& wb = Blocks<BlockQ6_K>(w)[b];
    const BlockQ8_K& xb = Blocks<BlockQ8_K>(x)[b];
    std::int32_t sumi = 0;
    for (int i = 0; i < 256; ++i) sumi += wb.scales[i / 16] * RefQ6_K(wb, i) * xb.qs[i];
    sum += KBlock(xb.d, wb.d, sumi);
  }
  return sum;
}

}  // namespace

std::optional<GgmlType> DotActivationType(GgmlType weight) {
  switch (weight) {
    case GgmlType::kQ8_0:
    case GgmlType::kQ4_0:
      return GgmlType::kQ8_0;
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
      return GgmlType::kQ8_K;
    default:
      return std::nullopt;
  }
}

void QuantizeRowQ8_K(std::span<const float> src, std::span<BlockQ8_K> dst) {
  RML_CHECK(src.size() == dst.size() * kSuperBlock, "Q8_K size mismatch");
  if (internal::BestX86Isa() != internal::X86Isa::kNone) {
    internal::QuantizeRowQ8_KAvx2(src, dst);
    return;
  }
  for (std::size_t b = 0; b < dst.size(); ++b) {
    const float* x = src.data() + b * kSuperBlock;
    float amax = 0.0f;
    for (std::size_t i = 0; i < kSuperBlock; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    BlockQ8_K& out = dst[b];
    out.d = d;
    for (std::size_t i = 0; i < kSuperBlock; ++i) {
      out.qs[i] = static_cast<std::int8_t>(std::nearbyint(x[i] * id));
    }
    for (std::size_t g = 0; g < kSuperBlock / 16; ++g) {
      int s = 0;
      for (std::size_t i = 0; i < 16; ++i) s += out.qs[16 * g + i];
      out.bsums[g] = static_cast<std::int16_t>(s);
    }
  }
}

Status QuantizeActivations(GgmlType type, std::span<const float> src, std::span<std::byte> dst) {
  const std::size_t elems = GgmlBlockElems(type);
  if ((type != GgmlType::kQ8_0 && type != GgmlType::kQ8_K) || src.size() % elems != 0 ||
      dst.size() != src.size() / elems * GgmlBlockBytes(type)) {
    return InvalidArgumentError("cannot quantize " + std::to_string(src.size()) +
                                " activations to " + std::string(GgmlTypeName(type)) + " in " +
                                std::to_string(dst.size()) + " bytes");
  }
  RML_DCHECK(reinterpret_cast<std::uintptr_t>(dst.data()) % alignof(BlockQ8_K) == 0,
             "misaligned activation buffer");
  const std::size_t blocks = src.size() / elems;
  if (type == GgmlType::kQ8_0) {
    QuantizeRowQ8_0(src, std::span<BlockQ8_0>(reinterpret_cast<BlockQ8_0*>(dst.data()), blocks));
  } else {
    QuantizeRowQ8_K(src, std::span<BlockQ8_K>(reinterpret_cast<BlockQ8_K*>(dst.data()), blocks));
  }
  return OkStatus();
}

float VecDot(GgmlType weight, const std::byte* w, const std::byte* x, std::int64_t n) {
  if (const internal::X86Isa isa = internal::BestX86Isa(); isa != internal::X86Isa::kNone) {
    return internal::VecDotX86(isa, weight, w, x, n);
  }
  const std::int64_t nb = n / static_cast<std::int64_t>(GgmlBlockElems(weight));
  switch (weight) {
    case GgmlType::kQ8_0:
      return DotQ8_0(w, x, nb);
    case GgmlType::kQ4_0:
      return DotQ4_0(w, x, nb);
    case GgmlType::kQ4_K:
      return DotQ4_K(w, x, nb);
    case GgmlType::kQ5_K:
      return DotQ5_K(w, x, nb);
    case GgmlType::kQ6_K:
      return DotQ6_K(w, x, nb);
    default:
      RML_CHECK(false, "no quantized dot product for this type");
      return 0.0f;
  }
}

static_assert(kDotPanelRows == internal::kPanelRows);

bool HasPanelDots(GgmlType weight) {
  return internal::HasPanelDotsX86(internal::BestX86Isa(), weight);
}

void PanelDots(GgmlType weight, const std::byte* rows, std::size_t row_bytes, std::int64_t cols,
               const std::byte* x, std::size_t x_bytes, std::int64_t n, float* out) {
  internal::PanelDotsX86(internal::BestX86Isa(), weight, rows, row_bytes, cols, x, x_bytes, n, out);
}

bool HasPackedDots(GgmlType weight) {
  return internal::HasPackedDotsX86(internal::BestX86Isa(), weight);
}

std::size_t PackedInputBytes(GgmlType activation, std::int64_t cols, std::int64_t n) {
  return internal::PackedInputBytesX86(internal::BestX86Isa(), activation, cols, n);
}

void PackInputs(GgmlType activation, const std::byte* x, std::size_t x_bytes, std::int64_t cols,
                std::int64_t n, std::byte* out) {
  internal::PackInputsX86(activation, x, x_bytes, cols, n, out);
}

void PackedDots(GgmlType weight, const std::byte* rows, std::size_t row_bytes, std::int64_t cols,
                const std::byte* packed, std::int64_t n, float* out) {
  static_assert(kMaxPackedInputs == internal::kPackedInputs);
  static_assert(kPackedDotRows == internal::kPackedRows);
  internal::PackedDotsX86(internal::BestX86Isa(), weight, rows, row_bytes, cols, packed, n, out);
}

std::string_view DotKernelName() {
  switch (internal::BestX86Isa()) {
    case internal::X86Isa::kAvx2:
      return "avx2";
    case internal::X86Isa::kAvx512Vnni:
      return "avx512-vnni";
    case internal::X86Isa::kAmxInt8:
      return "amx-int8";
    case internal::X86Isa::kNone:
      break;
  }
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
  return "neon-dotprod";
#elif defined(__ARM_NEON)
  return "neon";
#else
  return "scalar";
#endif
}

float VecDotRef(GgmlType weight, const std::byte* w, const std::byte* x, std::int64_t n) {
  const std::int64_t nb = n / static_cast<std::int64_t>(GgmlBlockElems(weight));
  switch (weight) {
    case GgmlType::kQ8_0:
      return RefQ8_0(w, x, nb);
    case GgmlType::kQ4_0:
      return RefQ4_0(w, x, nb);
    case GgmlType::kQ4_K:
      return RefWithMins<BlockQ4_K, RefQ4_K>(w, x, nb);
    case GgmlType::kQ5_K:
      return RefWithMins<BlockQ5_K, RefQ5_K>(w, x, nb);
    case GgmlType::kQ6_K:
      return RefQ6_K(w, x, nb);
    default:
      RML_CHECK(false, "no quantized dot product for this type");
      return 0.0f;
  }
}

}  // namespace rml::quant

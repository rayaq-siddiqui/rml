#ifndef RML_QUANT_DOT_X86_H_
#define RML_QUANT_DOT_X86_H_

// The x86-64 kernels behind VecDot and QuantizeRowQ8_K (rml/quant/dot.h),
// one set per instruction set. The library is compiled for baseline x86-64,
// so the best set the CPU has is picked when the program runs.

#include <cstddef>
#include <cstdint>
#include <span>

#include "rml/core/dtype.h"
#include "rml/quant/blocks.h"
#include "rml/quant/ggml_type.h"

namespace rml::quant::internal {

enum class X86Isa {
  kNone,        // not x86-64, or older than AVX2
  kAvx2,        // AVX2, FMA and F16C: Haswell (2013) and Zen on
  kAvx512Vnni,  // AVX-512 F/BW/DQ/VL and VNNI: Ice Lake and Zen 4 on
  kAmxInt8,     // those and AMX tiles with int8 products: Sapphire Rapids on
};

bool Supports(X86Isa isa);

// The best supported set; checked once. RML_X86_ISA=avx512, avx2 or none in
// the environment caps it, to time or debug what an older CPU would run.
X86Isa BestX86Isa();

// VecDot with `isa`'s kernel. `isa` must be supported and not kNone, and
// `weight` must have a quantized dot product.
float VecDotX86(X86Isa isa, GgmlType weight, const std::byte* w, const std::byte* x,
                std::int64_t n);

// HasPanelDots and PanelDots (rml/quant/dot.h) with `isa`'s kernels.
inline constexpr std::size_t kPanelRows = 16;
inline constexpr std::int64_t kBatchInputs = 256;
bool HasPanelDotsX86(X86Isa isa, GgmlType weight);
void PanelDotsX86(X86Isa isa, GgmlType weight, const std::byte* rows, std::size_t row_bytes,
                  std::int64_t cols, const std::byte* x, std::size_t x_bytes, std::int64_t n,
                  float* out, bool in_place = false);

// HasBatchDots, BatchBytes, QuantizeBatch and BatchDots (rml/quant/dot.h).
bool HasBatchDotsX86(X86Isa isa, GgmlType weight);
std::size_t BatchBytesX86(std::int64_t cols, std::int64_t n);
void QuantizeBatchX86(const float* x, std::int64_t cols, std::int64_t n, std::int64_t i,
                      std::byte* batch);
void BatchDotsX86(X86Isa isa, GgmlType weight, const std::byte* rows, std::size_t row_bytes,
                  std::int64_t cols, const std::byte* batch, std::int64_t n, float* out,
                  std::int64_t first_col = 0);

// QuantizeRowQ8_0 (rml/quant/dequantize.h) and QuantizeRowQ8_K for CPUs with
// at least AVX2.
void QuantizeRowQ8_0Avx2(std::span<const float> src, std::span<BlockQ8_0> dst);
void QuantizeRowQ8_KAvx2(std::span<const float> src, std::span<BlockQ8_K> dst);

}  // namespace rml::quant::internal

#endif  // RML_QUANT_DOT_X86_H_

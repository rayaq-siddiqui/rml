#ifndef RML_QUANT_DOT_H_
#define RML_QUANT_DOT_H_

// Dot products between a quantized weight row and activations quantized to
// int8 on the fly, the inner loop of quantized matrix-vector products.
// https://rayaq.ca/ml-models/quantization
//
// Each weight type is paired with an activation format whose blocks line up
// with its own: Q8_0 and Q4_0 weights with Q8_0 activations (32 per block),
// the K-quants with Q8_K activations (256 per block, plus the sum of every 16
// values so a K-quant's per-sub-block minimum costs one multiply). Within a
// block every product is an exact int32 sum; only the block scales are
// floating point. That is what makes these fast — integer multiply-adds over
// a quarter of the bytes an f32 dot product reads — and what lets the
// optimized kernels be tested exactly against the scalar references.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "rml/core/status.h"
#include "rml/quant/blocks.h"
#include "rml/quant/ggml_type.h"

namespace rml::quant {

// The activation type `weight` is dotted against, or nullopt if `weight` has
// no quantized dot product (it is then multiplied in f32).
std::optional<GgmlType> DotActivationType(GgmlType weight);

// Q8_K quantization: d = max|x| / 127, q = round(x / d), and the sum of each
// group of 16 q. `src.size()` must be dst.size() * 256.
void QuantizeRowQ8_K(std::span<const float> src, std::span<BlockQ8_K> dst);

// Quantizes `src` (whole blocks) to `type` (Q8_0 or Q8_K) into `dst`, which
// must hold exactly the blocks' bytes. InvalidArgument otherwise.
Status QuantizeActivations(GgmlType type, std::span<const float> src, std::span<std::byte> dst);

// The dot product of `n` elements: one row of `weight`-typed blocks against
// the same span of activations in DotActivationType(weight). Both pointers
// must be aligned for their block types, as file mappings and vector buffers
// are. `weight` must have a quantized dot product.
float VecDot(GgmlType weight, const std::byte* w, const std::byte* x, std::int64_t n);

// Weight rows PanelDots multiplies together.
inline constexpr std::int64_t kDotPanelRows = 16;

// Whether PanelDots has a kernel for `weight` on this CPU.
bool HasPanelDots(GgmlType weight);

// out[i * kDotPanelRows + r] = VecDot of weight row r and input i, up to f32
// rounding, for kDotPanelRows rows `row_bytes` apart and `n` inputs `x_bytes`
// apart, `cols` elements each. A handful of inputs or more get the rows
// rearranged for them; fewer read the rows in place.
void PanelDots(GgmlType weight, const std::byte* rows, std::size_t row_bytes, std::int64_t cols,
               const std::byte* x, std::size_t x_bytes, std::int64_t n, float* out);

// Packed products: on CPUs with AMX or AVX-512 VNNI the inputs are rearranged
// once for all weight rows, after which a few inputs cost little more than one. The
// result for one input does not depend on the others or on their number, to
// the last bit.
inline constexpr std::int64_t kPackedDotTile = 16;     // Inputs come in tiles of 16.
inline constexpr std::int64_t kPackedDotRows = 32;     // Weight rows per call.
inline constexpr std::int64_t kMaxPackedInputs = 128;  // Per call of PackedDots.

bool HasPackedDots(GgmlType weight);

// Bytes that PackInputs fills for `n` inputs of `cols` elements of activation
// type `activation`; 0 if this CPU has no packed products.
std::size_t PackedInputBytes(GgmlType activation, std::int64_t cols, std::int64_t n);

// Rearranges `n` quantized inputs, `x_bytes` apart, into `out`, which must be
// aligned to 64 bytes. Tiles are independent: inputs from 16 t on start at
// PackedInputBytes(activation, cols, 16 t).
void PackInputs(GgmlType activation, const std::byte* x, std::size_t x_bytes, std::int64_t cols,
                std::int64_t n, std::byte* out);

// out[i * kPackedDotRows + r] = VecDot of weight row r and input i, for
// kPackedDotRows rows and the first `n` <= kMaxPackedInputs inputs at `packed`.
void PackedDots(GgmlType weight, const std::byte* rows, std::size_t row_bytes, std::int64_t cols,
                const std::byte* packed, std::int64_t n, float* out);

// Names the kernels this process uses ("avx512-vnni"). Kernels differ in f32
// rounding, so results saved for reuse should record it.
std::string_view DotKernelName();

// The definition: each element decoded on its own, exactly as the block
// format describes it, with the same int32 block sums and float combination.
float VecDotRef(GgmlType weight, const std::byte* w, const std::byte* x, std::int64_t n);

}  // namespace rml::quant

#endif  // RML_QUANT_DOT_H_

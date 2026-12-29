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
// rearranged for them; fewer read the rows in place. `in_place` reads them in
// place for any n, which makes each output the same to the bit as with n = 1.
void PanelDots(GgmlType weight, const std::byte* rows, std::size_t row_bytes, std::int64_t cols,
               const std::byte* x, std::size_t x_bytes, std::int64_t n, float* out,
               bool in_place = false);

// Up to kDotBatchInputs inputs quantized as DotActivationType(weight) and laid
// out for BatchDots, the fastest way to multiply several inputs by one matrix
// where HasBatchDots(weight).
inline constexpr std::int64_t kDotBatchInputs = 256;
bool HasBatchDots(GgmlType weight);

// Bytes of a batch of `n` inputs of `cols` elements.
std::size_t BatchBytes(std::int64_t cols, std::int64_t n);

// Quantizes input `i` of `n` into `batch`, which must be aligned to 64 bytes.
// Different inputs may be written from different threads.
void QuantizeBatch(const float* x, std::int64_t cols, std::int64_t n, std::int64_t i,
                   std::byte* batch);

// PanelDots for the inputs of a batch. Each output is the same to the bit
// whatever the batch's size. With a `first_col`, a multiple of 256, adds the
// products of elements [first_col, cols) to `out` instead: doing a product in
// such parts, in order, changes no bit of it either.
void BatchDots(GgmlType weight, const std::byte* rows, std::size_t row_bytes, std::int64_t cols,
               const std::byte* batch, std::int64_t n, float* out, std::int64_t first_col = 0);

// The definition: each element decoded on its own, exactly as the block
// format describes it, with the same int32 block sums and float combination.
float VecDotRef(GgmlType weight, const std::byte* w, const std::byte* x, std::int64_t n);

}  // namespace rml::quant

#endif  // RML_QUANT_DOT_H_

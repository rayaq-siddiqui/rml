#ifndef RML_QUANT_TILE_DOT_H_
#define RML_QUANT_TILE_DOT_H_

// Weight rows in place against many inputs, with AMX tiles: how a prompt or a
// batch of guessed tokens is multiplied on Sapphire Rapids and later.
// https://rayaq.ca/ml-models/quantization
//
// The inputs are rearranged once per product and then shared by every row, so
// the weights never have to be: a tile of weights is 16 rows of 64 consecutive
// elements, as the file stores them. The results are those of PanelDots
// (rml/quant/dot.h) bit for bit whatever the number of inputs, so a token's
// logits do not depend on the batch it was run in.

#include <cstddef>
#include <cstdint>

#include "rml/quant/ggml_type.h"

namespace rml::quant {

// Whether TileDots has a kernel for `weight` on this CPU.
bool HasTileDots(GgmlType weight);

// Inputs sharing one tile.
inline constexpr std::int64_t kTileInputs = 16;

// Bytes that `n` packed inputs of `cols` elements take.
std::size_t TileInputBytes(GgmlType weight, std::int64_t cols, std::int64_t n);

// Packs inputs [first, last) of `n`, in DotActivationType(weight) and `x_bytes`
// apart, into the 64-byte aligned `packed`. `first` must be a multiple of
// kTileInputs, so that threads can share the work.
void PackTileInputs(GgmlType weight, const std::byte* x, std::size_t x_bytes, std::int64_t cols,
                    std::int64_t first, std::int64_t last, std::int64_t n, std::byte* packed);

// out[i * 16 + r] = the dot product of weight row r and input i, for 16 rows
// `row_bytes` apart and all `n` packed inputs. `out` has room for n rounded up
// to a multiple of kTileInputs, at most kMaxTileInputs.
inline constexpr std::int64_t kMaxTileInputs = 256;
void TileDots(GgmlType weight, const std::byte* rows, std::size_t row_bytes, std::int64_t cols,
              const std::byte* packed, std::int64_t n, float* out);

}  // namespace rml::quant

#endif  // RML_QUANT_TILE_DOT_H_

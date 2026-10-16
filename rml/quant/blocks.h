#ifndef RML_QUANT_BLOCKS_H_
#define RML_QUANT_BLOCKS_H_

// Byte layouts of ggml's quantized blocks, matching GGUF files exactly.
// https://rayaq.ca/ml-models/quantization
//
// Legacy types (32 elements per block) store one f16 scale `d` and, for the
// "_1" variants, an f16 minimum `m`: x = d * q (+ m). The 5-bit types keep
// the fifth bit of all 32 values in a separate `qh` word.
//
// K-quants group 256 elements into a super-block of 16 or 8 sub-blocks. Each
// sub-block has its own small integer scale (and minimum), and those are in
// turn scaled by the super-block's f16 `d` (and `dmin`). Spending 4 to 6 bits
// on per-sub-block scales costs far less than an f16 per 32 values and fits
// the weight distribution better, which is why Q4_K_M beats Q4_0 at nearly
// the same size. Q8_0 and Q4_0 live in rml/core/dtype.h as BlockQ8_0 and
// BlockQ4_0 since Tensor stores them natively.

#include <cstddef>
#include <cstdint>

#include "rml/core/dtype.h"

namespace rml::quant {

inline constexpr std::size_t kSuperBlock = 256;

// x = d * q + m, q in [0, 16): low nibbles are elements 0..15, high 16..31.
struct BlockQ4_1 {
  Float16 d;
  Float16 m;
  std::uint8_t qs[kQuantBlock / 2];
};

// x = d * (q - 16), q in [0, 32); bit j of qh is the fifth bit of element j.
struct BlockQ5_0 {
  Float16 d;
  std::uint8_t qh[4];
  std::uint8_t qs[kQuantBlock / 2];
};

// x = d * q + m, q in [0, 32).
struct BlockQ5_1 {
  Float16 d;
  Float16 m;
  std::uint8_t qh[4];
  std::uint8_t qs[kQuantBlock / 2];
};

// x = d * q; s = d * sum(q) is cached for dot products.
struct BlockQ8_1 {
  Float16 d;
  Float16 s;
  std::int8_t qs[kQuantBlock];
};

// 16 sub-blocks of 16; scales[i] packs a 4-bit scale (low) and 4-bit min
// (high). x = d * scale * q - dmin * min, q in [0, 4).
struct BlockQ2_K {
  std::uint8_t scales[kSuperBlock / 16];
  std::uint8_t qs[kSuperBlock / 4];
  Float16 d;
  Float16 dmin;
};

// 16 sub-blocks of 16 with 6-bit signed scales (offset 32) packed in 12
// bytes. x = d * (scale - 32) * (q - 4), with the low two bits of q in qs and
// the third bit in hmask (a set bit means no -4).
struct BlockQ3_K {
  std::uint8_t hmask[kSuperBlock / 8];
  std::uint8_t qs[kSuperBlock / 4];
  std::uint8_t scales[12];
  Float16 d;
};

// 8 sub-blocks of 32 with 6-bit scales and mins packed in 12 bytes.
// x = d * scale * q - dmin * min, q in [0, 16).
struct BlockQ4_K {
  Float16 d;
  Float16 dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[kSuperBlock / 2];
};

// Q4_K plus a fifth bit per element in qh, q in [0, 32).
struct BlockQ5_K {
  Float16 d;
  Float16 dmin;
  std::uint8_t scales[12];
  std::uint8_t qh[kSuperBlock / 8];
  std::uint8_t qs[kSuperBlock / 2];
};

// 16 sub-blocks of 16 with int8 scales. x = d * scale * (q - 32), with the
// low four bits of q in ql and the high two in qh.
struct BlockQ6_K {
  std::uint8_t ql[kSuperBlock / 2];
  std::uint8_t qh[kSuperBlock / 4];
  std::int8_t scales[kSuperBlock / 16];
  Float16 d;
};

// Activations for K-quant dot products: an f32 scale, int8 values and the
// sum of each group of 16 values.
struct BlockQ8_K {
  float d;
  std::int8_t qs[kSuperBlock];
  std::int16_t bsums[kSuperBlock / 16];
};

static_assert(sizeof(BlockQ4_1) == 20);
static_assert(sizeof(BlockQ5_0) == 22);
static_assert(sizeof(BlockQ5_1) == 24);
static_assert(sizeof(BlockQ8_1) == 36);
static_assert(sizeof(BlockQ2_K) == 84);
static_assert(sizeof(BlockQ3_K) == 110);
static_assert(sizeof(BlockQ4_K) == 144);
static_assert(sizeof(BlockQ5_K) == 176);
static_assert(sizeof(BlockQ6_K) == 210);
static_assert(sizeof(BlockQ8_K) == 292);

}  // namespace rml::quant

#endif  // RML_QUANT_BLOCKS_H_

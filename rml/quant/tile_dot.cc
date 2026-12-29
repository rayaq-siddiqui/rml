#include "rml/quant/tile_dot.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "rml/core/check.h"
#include "rml/quant/blocks.h"
#include "rml/quant/dot_x86.h"
#include "rml/quant/ggml_type.h"

#if defined(__x86_64__)
#include <immintrin.h>

#include "rml/core/dtype.h"
#endif

namespace rml::quant {

#if defined(__x86_64__)

namespace {

// ---- How it works --------------------------------------------------------
//
// `tdpb..d` adds A B to a tile of int32 sums, A being 16 rows of 64 bytes and
// B 16 rows of 16 four-byte groups. It spends a cycle per row of A, so half
// full tiles waste half of it, and storing sums costs as much as a product.
//
// K-quants scale every 16 or 32 elements, which would mean half-full tiles and
// a store per sub-block. Instead the scale is folded into the weights: scale *
// q has 10 to 13 bits, and splits into two bytes with
//
//   scale * q = low + 2^kShift * high   (exactly).
//
// Each is a full tile, both sums run over the whole 256-element block, and
// only two tiles per block and 16 inputs are ever stored. Weights are A, so
// they need unpacking but no transposing; inputs are B, transposed once for
// all rows.
//
// Tiles: 0-3 sums (low and high for two groups of 16 inputs, so that products
// with a latency of 52 cycles do not wait for each other), 4-5 inputs, 6-7
// low and high weights.
//
// Q8_0 has a scale per 32 elements and nothing to fold: its tiles are read
// straight from the file, half full, and four blocks' sums are in flight. Q4_0
// is the same once its nibbles are bytes.

#define RML_TILE                                                                     \
  __attribute__((                                                                    \
      target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c,amx-tile," \
             "amx-int8")))

constexpr std::size_t kRows = internal::kPanelRows;
constexpr int kChunks = static_cast<int>(kSuperBlock) / 64;

// A chunk is two sub-blocks of 32 elements: those that K-quants keep in the low
// (chunks 0 and 2) or high nibbles (1 and 3) of 64 consecutive bytes, so that
// Q4_K is unpacked without moving bytes between lanes.
constexpr int kSubBlock[kChunks][2] = {{0, 2}, {1, 3}, {4, 6}, {5, 7}};

// 16 inputs' share of one 256-element block.
struct alignas(64) TileInputK {
  std::int8_t q[kChunks][16][64];  // [chunk][group of 4][input][element], see kSubBlock
  std::int16_t sums[4][16][2];     // [pair][input][sum of 32 values]
  float d[16];
};

// The same for a 32-element block.
struct alignas(64) TileInput8 {
  std::int8_t q[8][64];
  float d[16];
};

struct alignas(64) TileWeights {
  std::uint8_t low[kChunks][kRows][64];
  std::uint8_t high[kChunks][kRows][64];  // int8 for Q6_K
  std::int16_t mins[kRows][8];
  float d[kRows];
  float dmin[kRows];
};

struct alignas(64) TileSums {
  std::int32_t sums[kRows][16];  // [row][input]
};

struct alignas(64) TileConfig {
  std::uint8_t palette = 1;
  std::uint8_t start_row = 0;
  std::uint8_t reserved[14] = {};
  std::uint16_t bytes_per_row[16] = {};
  std::uint8_t rows[16] = {};
};
static_assert(sizeof(TileConfig) == 64);

// The compiler does not see that tile loads read memory.
inline void MemoryBarrier() { __asm__ volatile("" ::: "memory"); }

template <class Block>
const Block* Blocks(const std::byte* p) {
  return reinterpret_cast<const Block*>(p);
}

RML_TILE inline float ToF32(Float16 h) {
  std::uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return _cvtsh_ss(bits);
}

// Q4_K and Q5_K scales and mins, a byte each (see dot_x86.cc).
inline void UnpackScalesMins(const std::uint8_t (&packed)[12], std::uint64_t& scales,
                             std::uint64_t& mins) {
  std::uint32_t s[3];
  std::memcpy(s, packed, sizeof(s));
  constexpr std::uint32_t kLow6 = 0x3F3F3F3F;
  constexpr std::uint32_t kLow4 = 0x0F0F0F0F;
  constexpr std::uint32_t kTop2 = 0x30303030;
  const std::uint64_t scales_high = (s[2] & kLow4) | ((s[0] >> 2) & kTop2);
  const std::uint64_t mins_high = ((s[2] >> 4) & kLow4) | ((s[1] >> 2) & kTop2);
  scales = (s[0] & kLow6) | (scales_high << 32);
  mins = (s[1] & kLow6) | (mins_high << 32);
}

// The two halves' constants, one per sub-block of a chunk.
RML_TILE inline __m512i Halves(__m256i first, __m256i second) {
  return _mm512_inserti64x4(_mm512_castsi256_si512(first), second, 1);
}

// Shuffles scales 2s and 2s + 1 of sub-block s to the high bytes of words.
RML_TILE inline __m256i ScalePair(int s) {
  return _mm256_set_m128i(_mm_set1_epi16(static_cast<short>(((2 * s + 1) << 8) | 0x80)),
                          _mm_set1_epi16(static_cast<short>(((2 * s) << 8) | 0x80)));
}

RML_TILE inline __m512i Nibbles(const std::uint8_t* qs, int c) {
  const __m512i packed = _mm512_loadu_si512(qs + 64 * (c / 2));
  return _mm512_and_si512(c % 2 == 0 ? packed : _mm512_srli_epi16(packed, 4),
                          _mm512_set1_epi8(0xF));
}

// Chunk c of a block as unsigned bytes.
RML_TILE inline __m512i Unpack(const BlockQ4_K& w, int c) { return Nibbles(w.qs, c); }

RML_TILE inline __m512i Unpack(const BlockQ5_K& w, int c) {
  const __m512i q = Nibbles(w.qs, c);
  const __m512i qh =
      _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qh)));
  const __m512i bits = Halves(_mm256_set1_epi8(static_cast<char>(1 << kSubBlock[c][0])),
                              _mm256_set1_epi8(static_cast<char>(1 << kSubBlock[c][1])));
  return _mm512_mask_add_epi8(q, _mm512_test_epi8_mask(qh, bits), q, _mm512_set1_epi8(16));
}

RML_TILE inline __m512i Unpack(const BlockQ6_K& w, int c) {
  const int half = c / 2;
  const int odd = c % 2;
  const __m256i ql =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.ql + 64 * half + 32 * odd));
  const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qh + 32 * half));
  const __m512i low = Halves(ql, _mm256_srli_epi16(ql, 4));
  const __m512i high = odd == 0 ? Halves(_mm256_slli_epi16(qh, 4), qh)
                                : Halves(_mm256_slli_epi16(qh, 2), _mm256_srli_epi16(qh, 2));
  return _mm512_or_si512(_mm512_and_si512(low, _mm512_set1_epi8(0xF)),
                         _mm512_and_si512(high, _mm512_set1_epi8(0x30)));
}

// scale * q = scale % 8 * q + 8 * (scale / 8 * q). A factor below 8 keeps the
// product of a q below 32 in its byte, so one 16-bit multiply does two bytes.
template <class Block>
constexpr int kShift = std::is_same_v<Block, BlockQ6_K> ? 8 : 3;

template <class Block>
RML_TILE inline void FoldRow(const Block& w, std::size_t r, TileWeights& out) {
  std::uint64_t scales = 0;
  std::uint64_t mins = 0;
  UnpackScalesMins(w.scales, scales, mins);
  _mm_store_si128(reinterpret_cast<__m128i*>(out.mins[r]),
                  _mm_cvtepu8_epi16(_mm_cvtsi64_si128(static_cast<long long>(mins))));
  out.dmin[r] = ToF32(w.dmin);
  const __m512i all = _mm512_set1_epi64(static_cast<long long>(scales));
  const __m512i seven = _mm512_set1_epi8(7);
  const __m512i low = _mm512_and_si512(all, seven);
  const __m512i high = _mm512_and_si512(_mm512_srli_epi16(all, 3), seven);
#pragma GCC unroll 4
  for (int c = 0; c < kChunks; ++c) {
    const __m512i q = Unpack(w, c);
    // The sub-block's scale to the low byte of every word.
    const __m512i index = Halves(_mm256_set1_epi16(static_cast<short>(0x8000 | kSubBlock[c][0])),
                                 _mm256_set1_epi16(static_cast<short>(0x8000 | kSubBlock[c][1])));
    _mm512_store_si512(out.low[c][r], _mm512_mullo_epi16(q, _mm512_shuffle_epi8(low, index)));
    _mm512_store_si512(out.high[c][r], _mm512_mullo_epi16(q, _mm512_shuffle_epi8(high, index)));
  }
}

// scale * (q - 32), whose low byte is unsigned and high byte signed.
RML_TILE inline void FoldRow(const BlockQ6_K& w, std::size_t r, TileWeights& out) {
  const __m512i scales =
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w.scales)));
  const __m512i low_byte = _mm512_set1_epi16(0xFF);
  const __m512i bias = _mm512_set1_epi16(32);
#pragma GCC unroll 4
  for (int c = 0; c < kChunks; ++c) {
    const __m512i q = Unpack(w, c);
    // Two scales to a sub-block: to the high byte of their words, then down
    // with their signs.
    const __m512i index = Halves(ScalePair(kSubBlock[c][0]), ScalePair(kSubBlock[c][1]));
    const __m512i scale = _mm512_srai_epi16(_mm512_shuffle_epi8(scales, index), 8);
    const __m512i even =
        _mm512_mullo_epi16(_mm512_sub_epi16(_mm512_and_si512(q, low_byte), bias), scale);
    const __m512i odd = _mm512_mullo_epi16(_mm512_sub_epi16(_mm512_srli_epi16(q, 8), bias), scale);
    _mm512_store_si512(out.low[c][r], _mm512_or_si512(_mm512_and_si512(even, low_byte),
                                                      _mm512_slli_epi16(odd, 8)));
    _mm512_store_si512(out.high[c][r], _mm512_or_si512(_mm512_srli_epi16(even, 8),
                                                       _mm512_andnot_si512(low_byte, odd)));
  }
}

template <class Block>
inline void PrefetchNextRows(const Block* block, std::size_t row_bytes) {
  const char* p = reinterpret_cast<const char*>(block) + kRows * row_bytes;
  for (std::size_t line = 0; line < sizeof(Block); line += 64) {
    _mm_prefetch(p + line, _MM_HINT_T1);
  }
}

template <class Block>
RML_TILE void Fold(const std::byte* rows, std::size_t row_bytes, std::int64_t b, TileWeights& out) {
  for (std::size_t r = 0; r < kRows; ++r) {
    const Block* w = Blocks<Block>(rows + r * row_bytes) + b;
    PrefetchNextRows(w, row_bytes);
    out.d[r] = ToF32(w->d);
    FoldRow(*w, r, out);
  }
}

// Adds 16 inputs' dot products with a block of 16 rows to acc[row][input]. This
// takes as long as the products and does not overlap with them, so the inputs'
// sums stay in registers over the rows.
template <class Block>
RML_TILE inline void AddSums(const TileWeights& w, const TileInputK& x, const TileSums& low,
                             const TileSums& high, float* acc) {
  const __m512 xd = _mm512_load_ps(x.d);
  [[maybe_unused]] __m512i sums[4];
  if constexpr (!std::is_same_v<Block, BlockQ6_K>) {
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) sums[j] = _mm512_load_si512(x.sums[j]);
  }
  for (std::size_t r = 0; r < kRows; ++r) {
    const __m512i total =
        _mm512_add_epi32(_mm512_load_si512(low.sums[r]),
                         _mm512_slli_epi32(_mm512_load_si512(high.sums[r]), kShift<Block>));
    __m512 dot;
    if constexpr (std::is_same_v<Block, BlockQ6_K>) {
      dot = _mm512_mul_ps(_mm512_cvtepi32_ps(total), _mm512_set1_ps(w.d[r]));
    } else {
      __m512i offset = _mm512_setzero_si512();
#pragma GCC unroll 4
      for (int j = 0; j < 4; ++j) {
        const __m128 mins = _mm_load_ss(reinterpret_cast<const float*>(w.mins[r] + 2 * j));
        offset =
            _mm512_dpwssd_epi32(offset, sums[j], _mm512_castps_si512(_mm512_broadcastss_ps(mins)));
      }
      dot = _mm512_fmsub_ps(_mm512_cvtepi32_ps(total), _mm512_set1_ps(w.d[r]),
                            _mm512_mul_ps(_mm512_cvtepi32_ps(offset), _mm512_set1_ps(w.dmin[r])));
    }
    _mm512_store_ps(acc + 16 * r, _mm512_fmadd_ps(dot, xd, _mm512_load_ps(acc + 16 * r)));
  }
}

RML_TILE inline void Transpose16(__m512 (&m)[16]) {
  __m512i r[16];
  __m512i t[16];
#pragma GCC unroll 8
  for (int i = 0; i < 16; i += 2) {
    const __m512i a = _mm512_castps_si512(m[i]);
    const __m512i b = _mm512_castps_si512(m[i + 1]);
    t[i] = _mm512_unpacklo_epi32(a, b);
    t[i + 1] = _mm512_unpackhi_epi32(a, b);
  }
#pragma GCC unroll 4
  for (int i = 0; i < 16; i += 4) {
    r[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]);
    r[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
    r[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
    r[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
  }
#pragma GCC unroll 4
  for (int i = 0; i < 4; ++i) {
    const __m512i a = _mm512_shuffle_i32x4(r[i], r[i + 4], 0x88);
    const __m512i b = _mm512_shuffle_i32x4(r[i], r[i + 4], 0xDD);
    const __m512i c = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0x88);
    const __m512i d = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0xDD);
    m[i] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(a, c, 0x88));
    m[i + 4] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(b, d, 0x88));
    m[i + 8] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(a, c, 0xDD));
    m[i + 12] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(b, d, 0xDD));
  }
}

// acc[group][row][input] to out[input][row].
RML_TILE void WriteTransposed(const float* acc, std::int64_t groups, float* out) {
  for (std::int64_t g = 0; g < groups; ++g) {
    __m512 m[16];
#pragma GCC unroll 16
    for (int r = 0; r < 16; ++r) m[r] = _mm512_load_ps(acc + 256 * g + 16 * r);
    Transpose16(m);
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) _mm512_storeu_ps(out + 256 * g + 16 * i, m[i]);
  }
}

template <class Block>
RML_TILE void TileDotsK(const std::byte* rows, std::size_t row_bytes, std::int64_t blocks,
                        const TileInputK* x, std::int64_t groups, float* acc) {
  TileWeights w;
  TileSums sums[4];
  for (std::int64_t b = 0; b < blocks; ++b) {
    Fold<Block>(rows, row_bytes, b, w);
    MemoryBarrier();
    const TileInputK* in = x + b * groups;
    std::int64_t g = 0;
    for (; g + 2 <= groups; g += 2) {
      _tile_zero(0);
      _tile_zero(1);
      _tile_zero(2);
      _tile_zero(3);
#pragma GCC unroll 4
      for (int c = 0; c < kChunks; ++c) {
        _tile_loadd(4, in[g].q[c], 64);
        _tile_loadd(5, in[g + 1].q[c], 64);
        _tile_loadd(6, w.low[c], 64);
        _tile_loadd(7, w.high[c], 64);
        _tile_dpbusd(0, 6, 4);
        _tile_dpbusd(2, 6, 5);
        if constexpr (std::is_same_v<Block, BlockQ6_K>) {
          _tile_dpbssd(1, 7, 4);
          _tile_dpbssd(3, 7, 5);
        } else {
          _tile_dpbusd(1, 7, 4);
          _tile_dpbusd(3, 7, 5);
        }
      }
      _tile_stored(0, sums[0].sums, 64);
      _tile_stored(1, sums[1].sums, 64);
      _tile_stored(2, sums[2].sums, 64);
      _tile_stored(3, sums[3].sums, 64);
      MemoryBarrier();
      AddSums<Block>(w, in[g], sums[0], sums[1], acc + 256 * g);
      AddSums<Block>(w, in[g + 1], sums[2], sums[3], acc + 256 * (g + 1));
    }
    if (g < groups) {
      _tile_zero(0);
      _tile_zero(1);
#pragma GCC unroll 4
      for (int c = 0; c < kChunks; ++c) {
        _tile_loadd(4, in[g].q[c], 64);
        _tile_loadd(6, w.low[c], 64);
        _tile_loadd(7, w.high[c], 64);
        _tile_dpbusd(0, 6, 4);
        if constexpr (std::is_same_v<Block, BlockQ6_K>) {
          _tile_dpbssd(1, 7, 4);
        } else {
          _tile_dpbusd(1, 7, 4);
        }
      }
      _tile_stored(0, sums[0].sums, 64);
      _tile_stored(1, sums[1].sums, 64);
      MemoryBarrier();
      AddSums<Block>(w, in[g], sums[0], sums[1], acc + 256 * g);
    }
  }
}

// q - 8 for the 32 elements of a block.
RML_TILE inline void Unpack(const BlockQ4_0& w, std::int8_t* q) {
  const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.qs));
  const __m256i both = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
  _mm256_store_si256(
      reinterpret_cast<__m256i*>(q),
      _mm256_sub_epi8(_mm256_and_si256(both, _mm256_set1_epi8(0xF)), _mm256_set1_epi8(8)));
}

template <class Block>
RML_TILE void TileDots8(const std::byte* rows, std::size_t row_bytes, std::int64_t blocks,
                        const TileInput8* x, std::int64_t groups, float* acc) {
  constexpr std::int64_t kInFlight = 4;
  constexpr bool kUnpacked = std::is_same_v<Block, BlockQ4_0>;
  TileSums sums[kInFlight];
  alignas(64) std::int8_t unpacked[kInFlight][kRows][32];
  const auto stride = kUnpacked ? std::ptrdiff_t{32} : static_cast<std::ptrdiff_t>(row_bytes);
  for (std::int64_t first = 0; first < blocks; first += kInFlight) {
    const std::int64_t n = std::min(kInFlight, blocks - first);
    alignas(64) float d[kInFlight][kRows];
    for (std::size_t r = 0; r < kRows; ++r) {
      const Block* row = Blocks<Block>(rows + r * row_bytes) + first;
      const char* next = reinterpret_cast<const char*>(row) + kRows * row_bytes;
      for (std::size_t line = 0; line < static_cast<std::size_t>(n) * sizeof(Block); line += 64) {
        _mm_prefetch(next + line, _MM_HINT_T1);
      }
      for (std::int64_t b = 0; b < n; ++b) {
        d[b][r] = ToF32(row[b].d);
        if constexpr (kUnpacked) Unpack(row[b], unpacked[b][r]);
      }
    }
    if constexpr (kUnpacked) MemoryBarrier();
    const auto weights = [&](std::int64_t b) -> const void* {
      if constexpr (kUnpacked) return unpacked[b];
      return Blocks<Block>(rows)[first + b].qs;
    };
    for (std::int64_t g = 0; g < groups; ++g) {
      const auto input = [&](std::int64_t b) -> const TileInput8& {
        return x[(first + b) * groups + g];
      };
#define RML_BLOCK_PRODUCT(b)          \
  _tile_zero(b);                      \
  _tile_loadd(4, weights(b), stride); \
  _tile_loadd(5, input(b).q, 64);     \
  _tile_dpbssd(b, 4, 5);
      RML_BLOCK_PRODUCT(0)
      if (n > 1) {
        RML_BLOCK_PRODUCT(1)
      }
      if (n > 2) {
        RML_BLOCK_PRODUCT(2)
      }
      if (n > 3) {
        RML_BLOCK_PRODUCT(3)
      }
#undef RML_BLOCK_PRODUCT
      _tile_stored(0, sums[0].sums, 64);
      if (n > 1) _tile_stored(1, sums[1].sums, 64);
      if (n > 2) _tile_stored(2, sums[2].sums, 64);
      if (n > 3) _tile_stored(3, sums[3].sums, 64);
      MemoryBarrier();
      for (std::size_t r = 0; r < kRows; ++r) {
        __m512 sum = _mm512_load_ps(acc + 256 * g + 16 * static_cast<std::int64_t>(r));
        for (std::int64_t b = 0; b < n; ++b) {
          sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(sums[b].sums[r])),
                                _mm512_mul_ps(_mm512_set1_ps(d[b][r]), _mm512_load_ps(input(b).d)),
                                sum);
        }
        _mm512_store_ps(acc + 256 * g + 16 * static_cast<std::int64_t>(r), sum);
      }
    }
  }
}

RML_TILE void Configure(bool legacy) {
  TileConfig config;
  for (int t = 0; t < 8; ++t) {
    config.rows[t] = 16;
    config.bytes_per_row[t] = 64;
  }
  if (legacy) {
    config.bytes_per_row[4] = 32;
    config.rows[5] = 8;
  }
  MemoryBarrier();
  _tile_loadconfig(&config);
}

RML_TILE void Release() { _tile_release(); }

RML_TILE void PackK(const std::byte* x, std::size_t x_bytes, std::int64_t blocks,
                    std::int64_t first, std::int64_t last, std::int64_t groups, TileInputK* out) {
  for (std::int64_t b = 0; b < blocks; ++b) {
    for (std::int64_t i = first; i < last; ++i) {
      const auto lane = static_cast<std::size_t>(i % kTileInputs);
      TileInputK& to = out[b * groups + i / kTileInputs];
      if (lane == 0 && last - i < kTileInputs) to = {};
      const BlockQ8_K& from = Blocks<BlockQ8_K>(x + static_cast<std::size_t>(i) * x_bytes)[b];
      for (std::size_t c = 0; c < static_cast<std::size_t>(kChunks); ++c) {
        for (std::size_t k = 0; k < 16; ++k) {
          const auto element = static_cast<std::size_t>(32 * kSubBlock[c][k / 8]) + 4 * (k % 8);
          std::memcpy(to.q[c][k] + 4 * lane, from.qs + element, 4);
        }
      }
      for (std::size_t j = 0; j < 8; ++j) {
        to.sums[j / 2][lane][j % 2] =
            static_cast<std::int16_t>(from.bsums[2 * j] + from.bsums[2 * j + 1]);
      }
      to.d[lane] = from.d;
    }
  }
}

RML_TILE void Pack8(const std::byte* x, std::size_t x_bytes, std::int64_t blocks,
                    std::int64_t first, std::int64_t last, std::int64_t groups, TileInput8* out) {
  for (std::int64_t b = 0; b < blocks; ++b) {
    for (std::int64_t i = first; i < last; ++i) {
      const auto lane = static_cast<std::size_t>(i % kTileInputs);
      TileInput8& to = out[b * groups + i / kTileInputs];
      if (lane == 0 && last - i < kTileInputs) to = {};
      const BlockQ8_0& from = Blocks<BlockQ8_0>(x + static_cast<std::size_t>(i) * x_bytes)[b];
      for (std::size_t k = 0; k < 8; ++k) std::memcpy(to.q[k] + 4 * lane, from.qs + 4 * k, 4);
      to.d[lane] = ToF32(from.d);
    }
  }
}

bool LegacyBlocks(GgmlType type) { return type == GgmlType::kQ8_0 || type == GgmlType::kQ4_0; }

std::int64_t Groups(std::int64_t n) { return (n + kTileInputs - 1) / kTileInputs; }

}  // namespace

bool HasTileDots(GgmlType weight) {
  switch (weight) {
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
    case GgmlType::kQ8_0:
    case GgmlType::kQ4_0:
      return internal::BestX86Isa() == internal::X86Isa::kAmxInt8;
    default:
      return false;
  }
}

std::size_t TileInputBytes(GgmlType weight, std::int64_t cols, std::int64_t n) {
  const std::int64_t blocks = cols / static_cast<std::int64_t>(GgmlBlockElems(weight));
  return static_cast<std::size_t>(blocks * Groups(n)) *
         (LegacyBlocks(weight) ? sizeof(TileInput8) : sizeof(TileInputK));
}

void PackTileInputs(GgmlType weight, const std::byte* x, std::size_t x_bytes, std::int64_t cols,
                    std::int64_t first, std::int64_t last, std::int64_t n, std::byte* packed) {
  RML_DCHECK(first % kTileInputs == 0, "tiles are packed whole");
  const std::int64_t blocks = cols / static_cast<std::int64_t>(GgmlBlockElems(weight));
  if (LegacyBlocks(weight)) {
    Pack8(x, x_bytes, blocks, first, last, Groups(n), reinterpret_cast<TileInput8*>(packed));
  } else {
    PackK(x, x_bytes, blocks, first, last, Groups(n), reinterpret_cast<TileInputK*>(packed));
  }
}

void TileDots(GgmlType weight, const std::byte* rows, std::size_t row_bytes, std::int64_t cols,
              const std::byte* packed, std::int64_t n, float* out) {
  RML_DCHECK(HasTileDots(weight) && n <= kMaxTileInputs, "no tile kernel");
  const std::int64_t blocks = cols / static_cast<std::int64_t>(GgmlBlockElems(weight));
  const std::int64_t groups = Groups(n);
  alignas(64) float acc[kMaxTileInputs * static_cast<std::int64_t>(kRows)];
  std::memset(acc, 0, static_cast<std::size_t>(groups) * 256 * sizeof(float));
  Configure(LegacyBlocks(weight));
  switch (weight) {
    case GgmlType::kQ8_0:
      TileDots8<BlockQ8_0>(rows, row_bytes, blocks, reinterpret_cast<const TileInput8*>(packed),
                           groups, acc);
      break;
    case GgmlType::kQ4_0:
      TileDots8<BlockQ4_0>(rows, row_bytes, blocks, reinterpret_cast<const TileInput8*>(packed),
                           groups, acc);
      break;
    case GgmlType::kQ4_K:
      TileDotsK<BlockQ4_K>(rows, row_bytes, blocks, reinterpret_cast<const TileInputK*>(packed),
                           groups, acc);
      break;
    case GgmlType::kQ5_K:
      TileDotsK<BlockQ5_K>(rows, row_bytes, blocks, reinterpret_cast<const TileInputK*>(packed),
                           groups, acc);
      break;
    case GgmlType::kQ6_K:
      TileDotsK<BlockQ6_K>(rows, row_bytes, blocks, reinterpret_cast<const TileInputK*>(packed),
                           groups, acc);
      break;
    default:
      RML_CHECK(false, "no tile kernel for this type");
  }
  Release();
  WriteTransposed(acc, groups, out);
}

#else

bool HasTileDots(GgmlType) { return false; }

std::size_t TileInputBytes(GgmlType, std::int64_t, std::int64_t) { return 0; }

void PackTileInputs(GgmlType, const std::byte*, std::size_t, std::int64_t, std::int64_t,
                    std::int64_t, std::int64_t, std::byte*) {
  RML_CHECK(false, "no tile kernels");
}

void TileDots(GgmlType, const std::byte*, std::size_t, std::int64_t, const std::byte*, std::int64_t,
              float*) {
  RML_CHECK(false, "no tile kernels");
}

#endif

}  // namespace rml::quant

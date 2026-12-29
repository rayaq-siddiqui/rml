#include "rml/quant/dot_x86.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string_view>
#include <type_traits>

#include "rml/core/check.h"
#include "rml/quant/blocks.h"
#include "rml/quant/ggml_type.h"

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>

#include "rml/core/dtype.h"
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif
#endif

namespace rml::quant::internal {

#if defined(__x86_64__)

namespace {

// ---- How the kernels work ------------------------------------------------
//
// x86 multiplies unsigned by signed bytes: AVX-512 VNNI's `vpdpbusd` adds
// four such products into each int32 lane, AVX2's `vpmaddubsw` adds two into
// each int16. The K-quants store q unsigned already, so Q4_K and Q5_K feed it
// straight in; Q6_K's q - 32 becomes q minus 32 times the activation sums the
// Q8_K block carries. Q8_0 and Q4_0 weights are signed, so the weight's sign
// moves to the activation: |w| * (sign(w) x). Activations are in [-127, 127],
// so that negation cannot overflow, and the largest int16 pair sum,
// 2 * 128 * 127, still fits.
//
// Sub-block scales are applied in int32 with `vpmaddwd`, whose second factor
// has the scale in its low half and 0 in its high half. That needs the
// products so far to fit in int16, which four of at most 63 * 127 do.
//
// Block sums are exact in int32 and each lane stays below 2^24, so its
// conversion to f32 is exact too. The lanes are then accumulated in f32
// across blocks and reduced once per row: the kernels differ from the
// reference only in the order of f32 additions.

#define RML_AVX2 __attribute__((target("avx2,fma,f16c")))
#define RML_AVX512 \
  __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma,f16c")))
#define RML_AMX                                                                            \
  __attribute__((                                                                          \
      target("amx-tile,amx-int8,avx512vbmi,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni," \
             "avx2,fma,f16c")))

template <class Block>
const Block* Blocks(const std::byte* p) {
  return reinterpret_cast<const Block*>(p);
}

RML_AVX2 inline float ToF32(Float16 h) {
  std::uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return _cvtsh_ss(bits);
}

// Q4_K and Q5_K scales and mins, a byte each, four to a word: pairs 0-3 are
// the low six bits of words 0 and 1; pairs 4-7 take their low nibbles from
// word 2 and their top two bits from the spare bits of words 0 and 1.
struct ScalesMins {
  std::uint64_t scales;
  std::uint64_t mins;
};

inline ScalesMins UnpackScalesMins(const std::uint8_t (&packed)[12]) {
  std::uint32_t s[3];
  std::memcpy(s, packed, sizeof(s));
  constexpr std::uint32_t kLow6 = 0x3F3F3F3F;
  constexpr std::uint32_t kLow4 = 0x0F0F0F0F;
  constexpr std::uint32_t kTop2 = 0x30303030;
  const std::uint64_t scales_high = (s[2] & kLow4) | ((s[0] >> 2) & kTop2);
  const std::uint64_t mins_high = ((s[2] >> 4) & kLow4) | ((s[1] >> 2) & kTop2);
  return {(s[0] & kLow6) | (scales_high << 32), (s[1] & kLow6) | (mins_high << 32)};
}

RML_AVX2 inline __m256i Load256(const void* p) {
  return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

RML_AVX2 inline __m128i Load128(const void* p) {
  return _mm_loadu_si128(static_cast<const __m128i*>(p));
}

RML_AVX2 inline float Sum256(__m256 v) {
  const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  const __m128 t = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
}

// The eight mins times the sums of the 32 activations each covers.
RML_AVX2 inline __m256i MinsTimesSums(std::uint64_t mins, const BlockQ8_K& x) {
  const __m128i m = _mm_cvtsi64_si128(static_cast<long long>(mins));
  return _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m, m)), Load256(x.bsums));
}

// The 32 values of a Q4_0 block plus 8, as unsigned bytes: low nibbles first.
RML_AVX2 inline __m256i UnpackQ4_0Biased(const BlockQ4_0& w) {
  const __m128i packed = Load128(w.qs);
  const __m256i nibbles = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
  return _mm256_and_si256(nibbles, _mm256_set1_epi8(0xF));
}

RML_AVX2 inline __m256i UnpackQ4_0(const BlockQ4_0& w) {
  return _mm256_sub_epi8(UnpackQ4_0Biased(w), _mm256_set1_epi8(8));
}

// Fetches the weights a few blocks on. A decode step streams every weight from
// memory once, and the hardware prefetcher restarts at each 4 KiB page. Qwen3
// 8B decodes 1.5x faster with it on a Xeon; 768 to 4096 bytes all help and
// 1536 did best. Prefetching past the end of the mapping is harmless.
constexpr std::size_t kPrefetchBytes = 1536;

template <class Block>
inline void PrefetchAhead(const Block* block) {
  const char* p = reinterpret_cast<const char*>(block) + kPrefetchBytes;
  for (std::size_t line = 0; line < sizeof(Block); line += 64) {
    _mm_prefetch(p + line, _MM_HINT_T0);
  }
}

// ---- AVX2 ----------------------------------------------------------------

RML_AVX2 inline __m256i SignedDotAvx2(__m256i w, __m256i x) {
  const __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
  return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}

RML_AVX2 float DotQ8_0Avx2(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const BlockQ8_0* wb = Blocks<BlockQ8_0>(w);
  const BlockQ8_0* xb = Blocks<BlockQ8_0>(x);
  __m256 acc = _mm256_setzero_ps();
  for (std::int64_t b = 0; b < nb; ++b) {
    PrefetchAhead(wb + b);
    const __m256i sums = SignedDotAvx2(Load256(wb[b].qs), Load256(xb[b].qs));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(ToF32(wb[b].d) * ToF32(xb[b].d)), _mm256_cvtepi32_ps(sums),
                          acc);
  }
  return Sum256(acc);
}

RML_AVX2 float DotQ4_0Avx2(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const BlockQ4_0* wb = Blocks<BlockQ4_0>(w);
  const BlockQ8_0* xb = Blocks<BlockQ8_0>(x);
  __m256 acc = _mm256_setzero_ps();
  for (std::int64_t b = 0; b < nb; ++b) {
    PrefetchAhead(wb + b);
    const __m256i sums = SignedDotAvx2(UnpackQ4_0(wb[b]), Load256(xb[b].qs));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(ToF32(wb[b].d) * ToF32(xb[b].d)), _mm256_cvtepi32_ps(sums),
                          acc);
  }
  return Sum256(acc);
}

// 32 unsigned q against 32 activations, times the sub-block's scale.
RML_AVX2 inline __m256i ScaledDotAvx2(__m256i q, const std::int8_t* x, std::uint64_t scale) {
  return _mm256_madd_epi16(_mm256_maddubs_epi16(q, Load256(x)),
                           _mm256_set1_epi16(static_cast<short>(scale & 0xFF)));
}

// Bit `bit` of each byte of `qh`, moved to bit 4.
RML_AVX2 inline __m256i FifthBitAvx2(__m256i qh, int bit) {
  const __m256i mask = _mm256_set1_epi8(static_cast<char>(1 << bit));
  const __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(qh, mask), mask);
  return _mm256_and_si256(set, _mm256_set1_epi8(16));
}

// Elements 32 k to 32 k + 31 of a block as unsigned bytes, in order.
RML_AVX2 inline __m256i UnpackNibbles32(const std::uint8_t* qs, int k) {
  const __m256i packed = Load256(qs + 32 * (k / 2));
  return _mm256_and_si256(k % 2 == 0 ? packed : _mm256_srli_epi16(packed, 4),
                          _mm256_set1_epi8(0xF));
}

RML_AVX2 inline __m256i Unpack32(const BlockQ4_K& w, int k) { return UnpackNibbles32(w.qs, k); }

RML_AVX2 inline __m256i Unpack32(const BlockQ5_K& w, int k) {
  return _mm256_or_si256(UnpackNibbles32(w.qs, k), FifthBitAvx2(Load256(w.qh), k));
}

// Quarter k % 4 of a 128-element half keeps its top bits in that bit pair of
// the half's qh bytes; quarters 0 and 1 are the low nibbles of ql.
RML_AVX2 inline __m256i Unpack32(const BlockQ6_K& w, int k) {
  const __m256i qh = Load256(w.qh + 32 * (k / 4));
  __m256i low = Load256(w.ql + 64 * (k / 4) + 32 * (k % 2));
  __m256i high = qh;
  switch (k % 4) {
    case 0:
      high = _mm256_slli_epi16(qh, 4);
      break;
    case 1:
      high = _mm256_slli_epi16(qh, 2);
      break;
    case 2:
      low = _mm256_srli_epi16(low, 4);
      break;
    default:
      low = _mm256_srli_epi16(low, 4);
      high = _mm256_srli_epi16(qh, 2);
  }
  return _mm256_or_si256(_mm256_and_si256(low, _mm256_set1_epi8(0xF)),
                         _mm256_and_si256(high, _mm256_set1_epi8(0x30)));
}

template <class Block>
RML_AVX2 float DotWithMinsAvx2(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const Block* wb = Blocks<Block>(w);
  const BlockQ8_K* xb = Blocks<BlockQ8_K>(x);
  __m256 acc = _mm256_setzero_ps();
  __m256 acc_mins = _mm256_setzero_ps();
  for (std::int64_t b = 0; b < nb; ++b) {
    PrefetchAhead(wb + b);
    const ScalesMins sm = UnpackScalesMins(wb[b].scales);
    __m256i sum = _mm256_setzero_si256();
#pragma GCC unroll 8
    for (int k = 0; k < 8; ++k) {
      sum = _mm256_add_epi32(
          sum, ScaledDotAvx2(Unpack32(wb[b], k), xb[b].qs + 32 * k, sm.scales >> (8 * k)));
    }
    acc = _mm256_fmadd_ps(_mm256_set1_ps(xb[b].d * ToF32(wb[b].d)), _mm256_cvtepi32_ps(sum), acc);
    acc_mins = _mm256_fmadd_ps(_mm256_set1_ps(xb[b].d * ToF32(wb[b].dmin)),
                               _mm256_cvtepi32_ps(MinsTimesSums(sm.mins, xb[b])), acc_mins);
  }
  return Sum256(_mm256_sub_ps(acc, acc_mins));
}

RML_AVX2 float DotQ6_KAvx2(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const BlockQ6_K* wb = Blocks<BlockQ6_K>(w);
  const BlockQ8_K* xb = Blocks<BlockQ8_K>(x);
  __m256 acc = _mm256_setzero_ps();
  for (std::int64_t b = 0; b < nb; ++b) {
    PrefetchAhead(wb + b);
    const __m256i scales = _mm256_cvtepi8_epi16(Load128(wb[b].scales));
    const __m256i offset = _mm256_slli_epi32(_mm256_madd_epi16(scales, Load256(xb[b].bsums)), 5);
    __m256i sum = _mm256_sub_epi32(_mm256_setzero_si256(), offset);
#pragma GCC unroll 8
    for (int k = 0; k < 8; ++k) {
      const __m256i pairs = _mm256_maddubs_epi16(Unpack32(wb[b], k), Load256(xb[b].qs + 32 * k));
      const __m256i scale = _mm256_set_m128i(_mm_set1_epi16(wb[b].scales[2 * k + 1]),
                                             _mm_set1_epi16(wb[b].scales[2 * k]));
      sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, scale));
    }
    acc = _mm256_fmadd_ps(_mm256_set1_ps(xb[b].d * ToF32(wb[b].d)), _mm256_cvtepi32_ps(sum), acc);
  }
  return Sum256(acc);
}

RML_AVX2 void QuantizeQ8_KAvx2(const float* x, BlockQ8_K& out) {
  const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  __m256 amax = _mm256_setzero_ps();
  for (std::size_t i = 0; i < kSuperBlock; i += 8) {
    amax = _mm256_max_ps(amax, _mm256_and_ps(_mm256_loadu_ps(x + i), magnitude));
  }
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, amax);
  float max = 0.0f;
  for (const float lane : lanes) max = lane > max ? lane : max;
  out.d = max / 127.0f;
  const __m256 id = _mm256_set1_ps(out.d != 0.0f ? 1.0f / out.d : 0.0f);
  const __m256i in_order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  for (std::size_t i = 0; i < kSuperBlock; i += 32) {
    __m256i q[4];
    for (std::size_t j = 0; j < 4; ++j) {
      q[j] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8 * j), id));
    }
    const __m256i bytes = _mm256_permutevar8x32_epi32(
        _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3])),
        in_order);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.qs + i), bytes);
    // Biasing to unsigned lets `vpsadbw` add the bytes eight at a time.
    const __m256i sums =
        _mm256_sad_epu8(_mm256_xor_si256(bytes, _mm256_set1_epi8(-128)), _mm256_setzero_si256());
    alignas(32) std::int64_t eights[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(eights), sums);
    out.bsums[i / 16] = static_cast<std::int16_t>(eights[0] + eights[1] - 16 * 128);
    out.bsums[i / 16 + 1] = static_cast<std::int16_t>(eights[2] + eights[3] - 16 * 128);
  }
}

// ---- AVX-512 VNNI --------------------------------------------------------

RML_AVX512 inline __m256i SignedDotVnni(__m256i w, __m256i x) {
  return _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
}

RML_AVX512 float DotQ8_0Vnni(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const BlockQ8_0* wb = Blocks<BlockQ8_0>(w);
  const BlockQ8_0* xb = Blocks<BlockQ8_0>(x);
  __m256 acc = _mm256_setzero_ps();
  for (std::int64_t b = 0; b < nb; ++b) {
    PrefetchAhead(wb + b);
    const __m256i sums = SignedDotVnni(Load256(wb[b].qs), Load256(xb[b].qs));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(ToF32(wb[b].d) * ToF32(xb[b].d)), _mm256_cvtepi32_ps(sums),
                          acc);
  }
  return Sum256(acc);
}

RML_AVX512 float DotQ4_0Vnni(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const BlockQ4_0* wb = Blocks<BlockQ4_0>(w);
  const BlockQ8_0* xb = Blocks<BlockQ8_0>(x);
  __m256 acc = _mm256_setzero_ps();
  for (std::int64_t b = 0; b < nb; ++b) {
    PrefetchAhead(wb + b);
    const __m256i sums = SignedDotVnni(UnpackQ4_0(wb[b]), Load256(xb[b].qs));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(ToF32(wb[b].d) * ToF32(xb[b].d)), _mm256_cvtepi32_ps(sums),
                          acc);
  }
  return Sum256(acc);
}

RML_AVX512 inline __m512i Load512(const void* p) { return _mm512_loadu_si512(p); }

// sum + scales * (the int32 lanes' dot products of unsigned q and x).
RML_AVX512 inline __m512i AddScaledDot(__m512i sum, __m512i q, const std::int8_t* x,
                                       __m512i scales) {
  return _mm512_dpwssd_epi32(sum, _mm512_dpbusd_epi32(_mm512_setzero_si512(), q, Load512(x)),
                             scales);
}

// Lane indices that repeat scales 2c and 2c + 1 eight times each.
RML_AVX512 inline __m512i PairIndex(int c) {
  return _mm512_inserti64x4(_mm512_set1_epi32(2 * c), _mm256_set1_epi32(2 * c + 1), 1);
}

// Elements 64 c to 64 c + 63 of a block as unsigned bytes, in order.
RML_AVX512 inline __m512i UnpackNibbles(const std::uint8_t* qs, int c) {
  const __m256i packed = Load256(qs + 32 * c);
  return _mm512_and_si512(
      _mm512_inserti64x4(_mm512_castsi256_si512(packed), _mm256_srli_epi16(packed, 4), 1),
      _mm512_set1_epi8(0xF));
}

RML_AVX512 inline __m512i Unpack(const BlockQ4_K& w, int c) { return UnpackNibbles(w.qs, c); }

RML_AVX512 inline __m512i Unpack(const BlockQ5_K& w, int c) {
  const __m512i q = UnpackNibbles(w.qs, c);
  const __m512i qh = _mm512_broadcast_i64x4(Load256(w.qh));
  const __m512i bits = _mm512_inserti64x4(_mm512_set1_epi8(static_cast<char>(1 << (2 * c))),
                                          _mm256_set1_epi8(static_cast<char>(1 << (2 * c + 1))), 1);
  return _mm512_mask_add_epi8(q, _mm512_test_epi8_mask(qh, bits), q, _mm512_set1_epi8(16));
}

// Quarter k of a 128-element half keeps its top bits in bit pair k of the
// half's qh bytes; its low nibbles are ql bytes 32 (k % 2) on, low half first.
RML_AVX512 inline __m512i Unpack(const BlockQ6_K& w, int c) {
  const int half = c / 2;
  const __m512i ql = Load512(w.ql + 64 * half);
  const __m256i qh = Load256(w.qh + 32 * half);
  __m512i low = ql;
  __m256i high0 = _mm256_slli_epi16(qh, 4);
  __m256i high1 = _mm256_slli_epi16(qh, 2);
  if (c % 2 == 1) {
    low = _mm512_srli_epi16(ql, 4);
    high0 = qh;
    high1 = _mm256_srli_epi16(qh, 2);
  }
  const __m512i high = _mm512_inserti64x4(_mm512_castsi256_si512(high0), high1, 1);
  return _mm512_or_si512(_mm512_and_si512(low, _mm512_set1_epi8(0xF)),
                         _mm512_and_si512(high, _mm512_set1_epi8(0x30)));
}

struct VnniSums {
  __m512 dots;
  __m512 offsets;  // to subtract
};

// Adds one super-block of w · x to the sums.
template <class Block>
RML_AVX512 inline void AddBlock(const Block& w, const BlockQ8_K& x, VnniSums& acc) {
  const ScalesMins sm = UnpackScalesMins(w.scales);
  const __m512i scales = _mm512_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(sm.scales)));
  __m512i sum = _mm512_setzero_si512();
#pragma GCC unroll 4
  for (int c = 0; c < 4; ++c) {
    sum = AddScaledDot(sum, Unpack(w, c), x.qs + 64 * c,
                       _mm512_permutexvar_epi32(PairIndex(c), scales));
  }
  acc.dots = _mm512_fmadd_ps(_mm512_set1_ps(x.d * ToF32(w.d)), _mm512_cvtepi32_ps(sum), acc.dots);
  acc.offsets = _mm512_fmadd_ps(
      _mm512_set1_ps(x.d * ToF32(w.dmin)),
      _mm512_cvtepi32_ps(_mm512_zextsi256_si512(MinsTimesSums(sm.mins, x))), acc.offsets);
}

RML_AVX512 inline void AddBlock(const BlockQ6_K& w, const BlockQ8_K& x, VnniSums& acc) {
  const __m512i first_scales = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
  const __m128i scales8 = Load128(w.scales);
  // Zero high halves keep `vpdpwssd` to the products' low halves.
  const __m512i scales = _mm512_and_si512(_mm512_cvtepi8_epi32(scales8), _mm512_set1_epi32(0xFFFF));
  const __m256i offset =
      _mm256_slli_epi32(_mm256_madd_epi16(_mm256_cvtepi8_epi16(scales8), Load256(x.bsums)), 5);
  __m512i sum = _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_zextsi256_si512(offset));
#pragma GCC unroll 4
  for (int c = 0; c < 4; ++c) {
    const __m512i index = _mm512_add_epi32(first_scales, _mm512_set1_epi32(4 * c));
    sum = AddScaledDot(sum, Unpack(w, c), x.qs + 64 * c, _mm512_permutexvar_epi32(index, scales));
  }
  acc.dots = _mm512_fmadd_ps(_mm512_set1_ps(x.d * ToF32(w.d)), _mm512_cvtepi32_ps(sum), acc.dots);
}

template <class Block>
RML_AVX512 float DotKVnni(const std::byte* w, const std::byte* x, std::int64_t nb) {
  VnniSums acc = {_mm512_setzero_ps(), _mm512_setzero_ps()};
  for (std::int64_t b = 0; b < nb; ++b) {
    PrefetchAhead(Blocks<Block>(w) + b);
    AddBlock(Blocks<Block>(w)[b], Blocks<BlockQ8_K>(x)[b], acc);
  }
  return _mm512_reduce_add_ps(_mm512_sub_ps(acc.dots, acc.offsets));
}

// ---- 16 weight rows in place against one input ---------------------------
//
// A decode step reads every weight from memory once, so its speed is how fast
// the rows stream in. Taking 16 rows a block at a time keeps 16 sequential
// reads going, and each block fetches the one it will need 16 rows later:
// 1.6 to 1.9 times the bytes per second of one row after another on a Sapphire
// Rapids Xeon. Unlike a panel, nothing is rearranged or copied.

constexpr int kRowPairs = static_cast<int>(kPanelRows) / 2;

template <class Block>
inline void PrefetchNextRows(const Block* block, std::size_t row_bytes) {
  const char* p = reinterpret_cast<const char*>(block) + kPanelRows * row_bytes;
  for (std::size_t line = 0; line < sizeof(Block); line += 64) {
    _mm_prefetch(p + line, _MM_HINT_T0);
  }
}

template <class Block>
RML_AVX512 void RowsKVnni(const std::byte* rows, std::size_t row_bytes, std::int64_t nb,
                          const std::byte* x, float* out) {
  VnniSums acc[kPanelRows];
  for (VnniSums& a : acc) a = {_mm512_setzero_ps(), _mm512_setzero_ps()};
  for (std::int64_t b = 0; b < nb; ++b) {
    for (std::size_t r = 0; r < kPanelRows; ++r) {
      const Block* w = Blocks<Block>(rows + r * row_bytes) + b;
      PrefetchNextRows(w, row_bytes);
      AddBlock(*w, Blocks<BlockQ8_K>(x)[b], acc[r]);
    }
  }
  for (std::size_t r = 0; r < kPanelRows; ++r) {
    out[r] = _mm512_reduce_add_ps(_mm512_sub_ps(acc[r].dots, acc[r].offsets));
  }
}

// ---- Panels: 16 weight rows against many inputs --------------------------
//
// With many inputs (a prompt), the weights are worth rearranging. One
// super-block of 16 rows is unpacked to bytes and transposed so that a vector
// holds four consecutive elements of every row; `vpdpbusd` against four
// broadcast activations then advances all 16 dot products at once, and the
// sums come out as one vector of 16 outputs with nothing to reduce. Every
// input reuses the unpacked 16 KiB from L1, and a sub-block's scales cost one
// multiply per 16 rows.
//
// AVX-512: a tile runs kPanelInputs inputs together: `vpdpbusd` takes 5 cycles and
// starts two a cycle, so about ten sums must be in flight. Registers: 10
// sums, 10 block totals, one weight vector.
//
// AVX2: a vector holds 8 rows, so a panel is two halves. `vpmaddubsw` sums
// pairs into int16, where 8 groups of Q4_K, 4 of Q5_K or 2 of Q6_K products
// fit before one `vpmaddwd` applies the scale and widens to int32. Registers
// for kPanelInputsAvx2 = 6 inputs: 6 int16 sums, 6 totals, one weight vector,
// one broadcast input, one scale vector; one spare.

constexpr int kGroups = static_cast<int>(kSuperBlock) / 4;
constexpr int kPanelInputs = 10;
constexpr int kPanelInputsAvx2 = 6;

struct alignas(64) PanelBlock {
  std::uint8_t q[kGroups][64];       // [group][row][element]
  std::int32_t scales[16][16];       // [sub-block][row], for AVX-512
  std::int16_t scales16[16][16][2];  // the same, each twice, for AVX2
  std::int16_t offsets[8][16][2];    // [pair of 16-value sums][row][sum]
  float d[16];
  float d_offset[16];
};

// Row r's word g becomes word r of vector g.
RML_AVX512 inline void Transpose16(__m512i (&r)[16]) {
  __m512i t[16];
#pragma GCC unroll 8
  for (int i = 0; i < 16; i += 2) {
    t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]);
    t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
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
    t[i] = _mm512_shuffle_i32x4(a, c, 0x88);
    t[i + 4] = _mm512_shuffle_i32x4(b, d, 0x88);
    t[i + 8] = _mm512_shuffle_i32x4(a, c, 0xDD);
    t[i + 12] = _mm512_shuffle_i32x4(b, d, 0xDD);
  }
#pragma GCC unroll 16
  for (int i = 0; i < 16; ++i) r[i] = t[i];
}

// Row r's word g becomes word r of vector g.
RML_AVX2 inline void Transpose8(__m256i (&r)[8]) {
  __m256i t[8];
#pragma GCC unroll 4
  for (int i = 0; i < 8; i += 2) {
    t[i] = _mm256_unpacklo_epi32(r[i], r[i + 1]);
    t[i + 1] = _mm256_unpackhi_epi32(r[i], r[i + 1]);
  }
#pragma GCC unroll 2
  for (int i = 0; i < 8; i += 4) {
    r[i] = _mm256_unpacklo_epi64(t[i], t[i + 2]);
    r[i + 1] = _mm256_unpackhi_epi64(t[i], t[i + 2]);
    r[i + 2] = _mm256_unpacklo_epi64(t[i + 1], t[i + 3]);
    r[i + 3] = _mm256_unpackhi_epi64(t[i + 1], t[i + 3]);
  }
#pragma GCC unroll 4
  for (int i = 0; i < 4; ++i) {
    t[i] = _mm256_permute2x128_si256(r[i], r[i + 4], 0x20);
    t[i + 4] = _mm256_permute2x128_si256(r[i], r[i + 4], 0x31);
  }
#pragma GCC unroll 8
  for (int i = 0; i < 8; ++i) r[i] = t[i];
}

template <class Block>
using PanelBlocks = const Block* [kPanelRows];

template <class Block>
RML_AVX512 void PackWeightsVnni(const PanelBlocks<Block>& blocks, PanelBlock& out) {
  for (int c = 0; c < 4; ++c) {
    __m512i words[16];
#pragma GCC unroll 16
    for (int r = 0; r < 16; ++r) words[r] = Unpack(*blocks[r], c);
    Transpose16(words);
#pragma GCC unroll 16
    for (int g = 0; g < 16; ++g) _mm512_store_si512(out.q[16 * c + g], words[g]);
  }
}

template <class Block>
RML_AVX2 void PackWeightsAvx2(const PanelBlocks<Block>& blocks, PanelBlock& out) {
  for (int half = 0; half < 2; ++half) {
#pragma GCC unroll 8
    for (int k = 0; k < 8; ++k) {
      __m256i words[8];
#pragma GCC unroll 8
      for (int r = 0; r < 8; ++r) words[r] = Unpack32(*blocks[8 * half + r], k);
      Transpose8(words);
#pragma GCC unroll 8
      for (int g = 0; g < 8; ++g) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(out.q[8 * k + g] + 32 * half), words[g]);
      }
    }
  }
}

template <class Block>
RML_AVX2 void PackScales(const PanelBlocks<Block>& blocks, PanelBlock& out) {
  const auto set_scale = [&out](int s, int r, int scale) {
    out.scales[s][r] = scale;
    out.scales16[s][r][0] = static_cast<std::int16_t>(scale);
    out.scales16[s][r][1] = static_cast<std::int16_t>(scale);
  };
  for (int r = 0; r < 16; ++r) {
    const Block& w = *blocks[r];
    out.d[r] = ToF32(w.d);
    if constexpr (std::is_same_v<Block, BlockQ6_K>) {
      out.d_offset[r] = 32.0f * out.d[r];
      for (int s = 0; s < 16; ++s) {
        set_scale(s, r, w.scales[s]);
        out.offsets[s / 2][r][s % 2] = w.scales[s];
      }
    } else {
      out.d_offset[r] = ToF32(w.dmin);
      const ScalesMins sm = UnpackScalesMins(w.scales);
      for (int s = 0; s < 8; ++s) {
        const auto min = static_cast<std::int16_t>((sm.mins >> (8 * s)) & 0xFF);
        set_scale(s, r, static_cast<int>((sm.scales >> (8 * s)) & 0xFF));
        out.offsets[s][r][0] = min;
        out.offsets[s][r][1] = min;
      }
    }
  }
}

RML_AVX512 inline __m512i BroadcastWord(const void* p) {
  std::int32_t word;
  std::memcpy(&word, p, sizeof(word));
  return _mm512_set1_epi32(word);
}

// Adds a super-block's 16 dot products with one input to `out`, given the
// scaled sums of its products.
RML_AVX512 inline void AddPanelBlock(const PanelBlock& w, const BlockQ8_K& x, __m512i total,
                                     float* out) {
  __m512i offset = _mm512_setzero_si512();
#pragma GCC unroll 8
  for (int j = 0; j < 8; ++j) {
    offset = _mm512_dpwssd_epi32(offset, _mm512_load_si512(w.offsets[j]),
                                 BroadcastWord(x.bsums + 2 * j));
  }
  const __m512 dot =
      _mm512_fmsub_ps(_mm512_cvtepi32_ps(total), _mm512_load_ps(w.d),
                      _mm512_mul_ps(_mm512_cvtepi32_ps(offset), _mm512_load_ps(w.d_offset)));
  _mm512_storeu_ps(out, _mm512_fmadd_ps(dot, _mm512_set1_ps(x.d), _mm512_loadu_ps(out)));
}

// Adds one super-block's dot products for `kInputs` inputs to out[i][row].
template <int kInputs, int kSubBlocks>
RML_AVX512 void PanelTile(const PanelBlock& w, const std::byte* x, std::size_t x_bytes,
                          float* out) {
  constexpr int kSubGroups = kGroups / kSubBlocks;
  const BlockQ8_K* xs[kInputs];
  __m512i total[kInputs];
#pragma GCC unroll 10
  for (int i = 0; i < kInputs; ++i) {
    xs[i] = Blocks<BlockQ8_K>(x + static_cast<std::size_t>(i) * x_bytes);
    total[i] = _mm512_setzero_si512();
  }
  for (int s = 0; s < kSubBlocks; ++s) {
    __m512i sum[kInputs];
#pragma GCC unroll 10
    for (int i = 0; i < kInputs; ++i) sum[i] = _mm512_setzero_si512();
    for (int g = s * kSubGroups; g < (s + 1) * kSubGroups; ++g) {
      const __m512i q = _mm512_load_si512(w.q[g]);
#pragma GCC unroll 10
      for (int i = 0; i < kInputs; ++i) {
        sum[i] = _mm512_dpbusd_epi32(sum[i], q, BroadcastWord(xs[i]->qs + 4 * g));
      }
    }
    const __m512i scales = _mm512_load_si512(w.scales[s]);
#pragma GCC unroll 10
    for (int i = 0; i < kInputs; ++i) {
      total[i] = _mm512_add_epi32(total[i], _mm512_mullo_epi32(sum[i], scales));
    }
  }
#pragma GCC unroll 10
  for (int i = 0; i < kInputs; ++i) {
    AddPanelBlock(w, *xs[i], total[i], out + static_cast<std::size_t>(i) * kPanelRows);
  }
}

RML_AVX2 inline __m256i BroadcastWord256(const void* p) {
  std::int32_t word;
  std::memcpy(&word, p, sizeof(word));
  return _mm256_set1_epi32(word);
}

RML_AVX2 inline __m256i Load256Aligned(const void* p) {
  return _mm256_load_si256(static_cast<const __m256i*>(p));
}

// PanelTile for rows 8 half to 8 half + 7. `kFlush` groups fit in int16.
template <int kInputs, int kSubBlocks, int kFlush>
RML_AVX2 void PanelTileAvx2(const PanelBlock& w, int half, const std::byte* x, std::size_t x_bytes,
                            float* out) {
  constexpr int kSubGroups = kGroups / kSubBlocks;
  const BlockQ8_K* xs[kInputs];
  __m256i total[kInputs];
#pragma GCC unroll 6
  for (int i = 0; i < kInputs; ++i) {
    xs[i] = Blocks<BlockQ8_K>(x + static_cast<std::size_t>(i) * x_bytes);
    total[i] = _mm256_setzero_si256();
  }
  for (int first = 0; first < kGroups; first += kFlush) {
    __m256i sum[kInputs];
#pragma GCC unroll 6
    for (int i = 0; i < kInputs; ++i) sum[i] = _mm256_setzero_si256();
#pragma GCC unroll 8
    for (int g = first; g < first + kFlush; ++g) {
      const __m256i q = Load256Aligned(w.q[g] + 32 * half);
#pragma GCC unroll 6
      for (int i = 0; i < kInputs; ++i) {
        sum[i] =
            _mm256_add_epi16(sum[i], _mm256_maddubs_epi16(q, BroadcastWord256(xs[i]->qs + 4 * g)));
      }
    }
    const __m256i scales = Load256Aligned(w.scales16[first / kSubGroups][8 * half]);
#pragma GCC unroll 6
    for (int i = 0; i < kInputs; ++i) {
      total[i] = _mm256_add_epi32(total[i], _mm256_madd_epi16(sum[i], scales));
    }
  }
#pragma GCC unroll 6
  for (int i = 0; i < kInputs; ++i) {
    __m256i offset = _mm256_setzero_si256();
#pragma GCC unroll 8
    for (int j = 0; j < 8; ++j) {
      offset = _mm256_add_epi32(offset, _mm256_madd_epi16(Load256Aligned(w.offsets[j][8 * half]),
                                                          BroadcastWord256(xs[i]->bsums + 2 * j)));
    }
    const __m256 dot = _mm256_fmsub_ps(
        _mm256_cvtepi32_ps(total[i]), _mm256_load_ps(w.d + 8 * half),
        _mm256_mul_ps(_mm256_cvtepi32_ps(offset), _mm256_load_ps(w.d_offset + 8 * half)));
    float* o = out + static_cast<std::size_t>(i) * kPanelRows + 8 * half;
    _mm256_storeu_ps(o, _mm256_fmadd_ps(dot, _mm256_set1_ps(xs[i]->d), _mm256_loadu_ps(o)));
  }
}

// Groups of four products that `vpmaddubsw` can sum in int16, two to a lane:
// 2 * max q * 127 each.
template <class Block>
constexpr int kFlushGroups = std::is_same_v<Block, BlockQ4_K>   ? 8
                             : std::is_same_v<Block, BlockQ5_K> ? 4
                                                                : 2;

template <class Block, bool kVnni>
void PanelDots(const std::byte* rows, std::size_t row_bytes, std::int64_t nb, const std::byte* x,
               std::size_t x_bytes, std::int64_t n, float* out) {
  constexpr int kSubBlocks = std::is_same_v<Block, BlockQ6_K> ? 16 : 8;
  constexpr int kFlush = kFlushGroups<Block>;
  std::memset(out, 0, static_cast<std::size_t>(n) * kPanelRows * sizeof(float));
  PanelBlock w;
  for (std::int64_t b = 0; b < nb; ++b) {
    const Block* blocks[kPanelRows];
    for (std::size_t r = 0; r < kPanelRows; ++r) {
      blocks[r] = Blocks<Block>(rows + r * row_bytes) + b;
    }
    PackScales<Block>(blocks, w);
    const auto input = [&](std::int64_t i) {
      return x + static_cast<std::size_t>(b) * sizeof(BlockQ8_K) +
             static_cast<std::size_t>(i) * x_bytes;
    };
    const auto output = [&](std::int64_t i) {
      return out + i * static_cast<std::int64_t>(kPanelRows);
    };
    if constexpr (kVnni) {
      PackWeightsVnni<Block>(blocks, w);
      std::int64_t i = 0;
      for (; i + kPanelInputs <= n; i += kPanelInputs) {
        PanelTile<kPanelInputs, kSubBlocks>(w, input(i), x_bytes, output(i));
      }
      for (; i + 4 <= n; i += 4) PanelTile<4, kSubBlocks>(w, input(i), x_bytes, output(i));
      for (; i < n; ++i) PanelTile<1, kSubBlocks>(w, input(i), x_bytes, output(i));
    } else {
      PackWeightsAvx2<Block>(blocks, w);
      for (int half = 0; half < 2; ++half) {
        std::int64_t i = 0;
        for (; i + kPanelInputsAvx2 <= n; i += kPanelInputsAvx2) {
          PanelTileAvx2<kPanelInputsAvx2, kSubBlocks, kFlush>(w, half, input(i), x_bytes,
                                                              output(i));
        }
        for (; i + 2 <= n; i += 2) {
          PanelTileAvx2<2, kSubBlocks, kFlush>(w, half, input(i), x_bytes, output(i));
        }
        for (; i < n; ++i) {
          PanelTileAvx2<1, kSubBlocks, kFlush>(w, half, input(i), x_bytes, output(i));
        }
      }
    }
  }
}

template <class Block>
void PanelDotsFor(X86Isa isa, const std::byte* rows, std::size_t row_bytes, std::int64_t nb,
                  const std::byte* x, std::size_t x_bytes, std::int64_t n, float* out) {
  if (isa == X86Isa::kAvx512Vnni) {
    PanelDots<Block, true>(rows, row_bytes, nb, x, x_bytes, n, out);
  } else {
    PanelDots<Block, false>(rows, row_bytes, nb, x, x_bytes, n, out);
  }
}

// ---- Panels of 32-element blocks -----------------------------------------
//
// Q8_0 and Q4_0 blocks have an f16 scale per 32 elements and no sums of the
// activations, so the block sums go to f32 every 8 groups. Up to 8 blocks of
// 16 rows are packed at a time and each input's f32 sums stay in registers
// across them. Weights are stored plus `kBias` to make them unsigned, and
// kBias times the block's activation sum comes off again; the sum costs a
// `vpsadbw` per input and block.
//
// AVX2 cannot do that for Q8_0: two products of a byte up to 255 overflow
// int16. Its weights stay signed, and |w| * (sign(w) x) is widened at once.

constexpr int kLegacyBlocks = 8;
constexpr int kLegacyGroups = static_cast<int>(kQuantBlock) / 4;

struct alignas(64) LegacyPanel {
  std::uint8_t q[kLegacyBlocks][kLegacyGroups][64];  // [block][group][row][element]
  float d[kLegacyBlocks][16];
};

template <class Block>
constexpr int kBias = std::is_same_v<Block, BlockQ8_0> ? 128 : 8;

template <bool kBiased>
RML_AVX2 inline __m256i UnpackLegacy(const BlockQ8_0& w) {
  const __m256i q = Load256(w.qs);
  return kBiased ? _mm256_xor_si256(q, _mm256_set1_epi8(-128)) : q;
}

template <bool kBiased>
RML_AVX2 inline __m256i UnpackLegacy(const BlockQ4_0& w) {
  return kBiased ? UnpackQ4_0Biased(w) : UnpackQ4_0(w);
}

template <class Block, bool kBiased>
RML_AVX2 void PackLegacy(const std::byte* rows, std::size_t row_bytes, std::int64_t first,
                         int blocks, LegacyPanel& out) {
  for (int b = 0; b < blocks; ++b) {
    for (int half = 0; half < 2; ++half) {
      __m256i words[8];
#pragma GCC unroll 8
      for (int r = 0; r < 8; ++r) {
        const auto row = static_cast<std::size_t>(8 * half + r);
        const Block& w = Blocks<Block>(rows + row * row_bytes)[first + b];
        words[r] = UnpackLegacy<kBiased>(w);
        out.d[b][row] = ToF32(w.d);
      }
      Transpose8(words);
#pragma GCC unroll 8
      for (int g = 0; g < 8; ++g) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(out.q[b][g] + 32 * half), words[g]);
      }
    }
  }
}

// The sum of a block's 32 activations.
RML_AVX2 inline int BlockSum(const BlockQ8_0& x) {
  const __m256i biased = _mm256_xor_si256(Load256(x.qs), _mm256_set1_epi8(-128));
  const __m256i fours = _mm256_sad_epu8(biased, _mm256_setzero_si256());
  const __m128i twos =
      _mm_add_epi32(_mm256_castsi256_si128(fours), _mm256_extracti128_si256(fours, 1));
  return _mm_cvtsi128_si32(_mm_add_epi32(twos, _mm_unpackhi_epi64(twos, twos))) - 32 * 128;
}

// Adds `blocks` blocks' dot products for `kInputs` inputs to out[i][row].
template <int kInputs, int kWeightBias>
RML_AVX512 void LegacyTileVnni(const LegacyPanel& w, int blocks, const std::byte* x,
                               std::size_t x_bytes, float* out) {
  const BlockQ8_0* xs[kInputs];
  __m512 acc[kInputs];
#pragma GCC unroll 10
  for (int i = 0; i < kInputs; ++i) {
    xs[i] = Blocks<BlockQ8_0>(x + static_cast<std::size_t>(i) * x_bytes);
    acc[i] = _mm512_loadu_ps(out + static_cast<std::size_t>(i) * kPanelRows);
  }
  for (int b = 0; b < blocks; ++b) {
    __m512i sum[kInputs];
#pragma GCC unroll 10
    for (int i = 0; i < kInputs; ++i) {
      sum[i] = _mm512_set1_epi32(-kWeightBias * BlockSum(xs[i][b]));
    }
#pragma GCC unroll 8
    for (int g = 0; g < kLegacyGroups; ++g) {
      const __m512i q = _mm512_load_si512(w.q[b][g]);
#pragma GCC unroll 10
      for (int i = 0; i < kInputs; ++i) {
        sum[i] = _mm512_dpbusd_epi32(sum[i], q, BroadcastWord(xs[i][b].qs + 4 * g));
      }
    }
    const __m512 d = _mm512_load_ps(w.d[b]);
#pragma GCC unroll 10
    for (int i = 0; i < kInputs; ++i) {
      acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum[i]),
                               _mm512_mul_ps(d, _mm512_set1_ps(ToF32(xs[i][b].d))), acc[i]);
    }
  }
#pragma GCC unroll 10
  for (int i = 0; i < kInputs; ++i) {
    _mm512_storeu_ps(out + static_cast<std::size_t>(i) * kPanelRows, acc[i]);
  }
}

// LegacyTileVnni for rows 8 half to 8 half + 7.
template <int kInputs, class Block>
RML_AVX2 void LegacyTileAvx2(const LegacyPanel& w, int half, int blocks, const std::byte* x,
                             std::size_t x_bytes, float* out) {
  const __m256i ones = _mm256_set1_epi16(1);
  const BlockQ8_0* xs[kInputs];
  __m256 acc[kInputs];
#pragma GCC unroll 4
  for (int i = 0; i < kInputs; ++i) {
    xs[i] = Blocks<BlockQ8_0>(x + static_cast<std::size_t>(i) * x_bytes);
    acc[i] = _mm256_loadu_ps(out + static_cast<std::size_t>(i) * kPanelRows + 8 * half);
  }
  for (int b = 0; b < blocks; ++b) {
    __m256i sum[kInputs];
#pragma GCC unroll 4
    for (int i = 0; i < kInputs; ++i) sum[i] = _mm256_setzero_si256();
#pragma GCC unroll 8
    for (int g = 0; g < kLegacyGroups; ++g) {
      const __m256i q = Load256Aligned(w.q[b][g] + 32 * half);
      const __m256i magnitude = _mm256_abs_epi8(q);
#pragma GCC unroll 4
      for (int i = 0; i < kInputs; ++i) {
        const __m256i word = BroadcastWord256(xs[i][b].qs + 4 * g);
        if constexpr (std::is_same_v<Block, BlockQ8_0>) {
          const __m256i pairs = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(word, q));
          sum[i] = _mm256_add_epi32(sum[i], _mm256_madd_epi16(pairs, ones));
        } else {
          sum[i] = _mm256_add_epi16(sum[i], _mm256_maddubs_epi16(q, word));
        }
      }
    }
    const __m256 d = _mm256_load_ps(w.d[b] + 8 * half);
#pragma GCC unroll 4
    for (int i = 0; i < kInputs; ++i) {
      if constexpr (std::is_same_v<Block, BlockQ4_0>) {
        sum[i] = _mm256_sub_epi32(_mm256_madd_epi16(sum[i], ones),
                                  _mm256_set1_epi32(kBias<Block> * BlockSum(xs[i][b])));
      }
      acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum[i]),
                               _mm256_mul_ps(d, _mm256_set1_ps(ToF32(xs[i][b].d))), acc[i]);
    }
  }
#pragma GCC unroll 4
  for (int i = 0; i < kInputs; ++i) {
    _mm256_storeu_ps(out + static_cast<std::size_t>(i) * kPanelRows + 8 * half, acc[i]);
  }
}

template <class Block>
void LegacyPanelDots(X86Isa isa, const std::byte* rows, std::size_t row_bytes, std::int64_t nb,
                     const std::byte* x, std::size_t x_bytes, std::int64_t n, float* out) {
  std::memset(out, 0, static_cast<std::size_t>(n) * kPanelRows * sizeof(float));
  LegacyPanel w;
  for (std::int64_t first = 0; first < nb; first += kLegacyBlocks) {
    const int blocks = static_cast<int>(std::min<std::int64_t>(kLegacyBlocks, nb - first));
    const auto input = [&](std::int64_t i) {
      return x + static_cast<std::size_t>(first) * sizeof(BlockQ8_0) +
             static_cast<std::size_t>(i) * x_bytes;
    };
    const auto output = [&](std::int64_t i) {
      return out + i * static_cast<std::int64_t>(kPanelRows);
    };
    if (isa == X86Isa::kAvx512Vnni) {
      PackLegacy<Block, true>(rows, row_bytes, first, blocks, w);
      std::int64_t i = 0;
      for (; i + kPanelInputs <= n; i += kPanelInputs) {
        LegacyTileVnni<kPanelInputs, kBias<Block>>(w, blocks, input(i), x_bytes, output(i));
      }
      for (; i + 4 <= n; i += 4) {
        LegacyTileVnni<4, kBias<Block>>(w, blocks, input(i), x_bytes, output(i));
      }
      for (; i < n; ++i) {
        LegacyTileVnni<1, kBias<Block>>(w, blocks, input(i), x_bytes, output(i));
      }
    } else {
      PackLegacy<Block, std::is_same_v<Block, BlockQ4_0>>(rows, row_bytes, first, blocks, w);
      for (int half = 0; half < 2; ++half) {
        std::int64_t i = 0;
        for (; i + 4 <= n; i += 4) {
          LegacyTileAvx2<4, Block>(w, half, blocks, input(i), x_bytes, output(i));
        }
        for (; i < n; ++i) {
          LegacyTileAvx2<1, Block>(w, half, blocks, input(i), x_bytes, output(i));
        }
      }
    }
  }
}

// 16 rows in place (see RowsKVnni), two to a vector: 8 f32 sums, and the
// weights plus kBias as in a panel. What that adds to a sum depends only on
// the input, so it is worked out once per block and starts the 16 rows' sums.
struct alignas(64) RowInput {
  std::int8_t q[2][kQuantBlock];
  std::int32_t start[16];
  float d;
};

constexpr std::int64_t kRowInputs = 32;  // Blocks prepared at a time.

template <class Block, int kInputs>
RML_AVX512 void RowsLegacyVnni(const std::byte* rows, std::size_t row_bytes, std::int64_t nb,
                               const std::byte* x, std::size_t x_bytes, float* out) {
  __m512 acc[kRowPairs][kInputs];
  for (auto& pair : acc) {
    for (__m512& a : pair) a = _mm512_setzero_ps();
  }
  RowInput in[kRowInputs][kInputs];
  for (std::int64_t first = 0; first < nb; first += kRowInputs) {
    const std::int64_t blocks = std::min(kRowInputs, nb - first);
    for (std::int64_t b = 0; b < blocks; ++b) {
      for (int i = 0; i < kInputs; ++i) {
        const BlockQ8_0& xb =
            Blocks<BlockQ8_0>(x + static_cast<std::size_t>(i) * x_bytes)[first + b];
        const __m512i q = _mm512_broadcast_i64x4(Load256(xb.qs));
        const __m512i zero = _mm512_setzero_si512();
        _mm512_store_si512(in[b][i].q, q);
        _mm512_store_si512(
            in[b][i].start,
            _mm512_sub_epi32(
                zero,
                _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(static_cast<char>(kBias<Block>)), q)));
        in[b][i].d = ToF32(xb.d);
      }
    }
    for (std::int64_t b = 0; b < blocks; ++b) {
#pragma GCC unroll 8
      for (std::size_t p = 0; p < kRowPairs; ++p) {
        const Block* w0 = Blocks<Block>(rows + 2 * p * row_bytes) + first + b;
        const Block* w1 = Blocks<Block>(rows + (2 * p + 1) * row_bytes) + first + b;
        PrefetchNextRows(w0, row_bytes);
        PrefetchNextRows(w1, row_bytes);
        const __m512i q = _mm512_inserti64x4(_mm512_castsi256_si512(UnpackLegacy<true>(*w0)),
                                             UnpackLegacy<true>(*w1), 1);
        const __m512 d =
            _mm512_insertf32x8(_mm512_set1_ps(ToF32(w0->d)), _mm256_set1_ps(ToF32(w1->d)), 1);
#pragma GCC unroll 4
        for (int i = 0; i < kInputs; ++i) {
          const __m512 sum = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
              _mm512_load_si512(in[b][i].start), q, _mm512_load_si512(in[b][i].q)));
          acc[p][i] = _mm512_fmadd_ps(sum, _mm512_mul_ps(d, _mm512_set1_ps(in[b][i].d)), acc[p][i]);
        }
      }
    }
  }
  for (std::size_t p = 0; p < kRowPairs; ++p) {
    for (std::size_t i = 0; i < kInputs; ++i) {
      out[i * kPanelRows + 2 * p] = Sum256(_mm512_castps512_ps256(acc[p][i]));
      out[i * kPanelRows + 2 * p + 1] = Sum256(_mm512_extractf32x8_ps(acc[p][i], 1));
    }
  }
}

// ---- AMX for 32-element blocks -----------------------------------------------------------------
//
// `tdpbssd` multiplies a tile of up to 16 inputs by a tile of 16 weight rows,
// both 4 bytes an element group, into 16 x 16 int32 sums. A panel's block is
// that weight tile already, and the inputs are read where they are, a row
// apart. Sums are stored and scaled after each 32-element block,
// because the scale changes there.
//
// A product takes about 50 cycles but one can start every 16, and a vector
// load that follows a tile store of the same bytes waits for it. So up to 64
// inputs go through four sum tiles at once, and the sums of one block are
// scaled only after the next block's products are under way.
//
// Tiles: 0-3 sums, 4 inputs, 5 weights, 6 the last n % 16 inputs. The compiler
// does not see that a tile load reads memory, hence the barrier after packing.

constexpr std::int64_t kTileInputs = 16;
constexpr std::int64_t kAmxInputs = 4 * kTileInputs;

struct alignas(64) TileConfig {
  std::uint8_t palette = 1;
  std::uint8_t start_row = 0;
  std::uint8_t reserved[14] = {};
  std::uint16_t bytes_per_row[16] = {};
  std::uint8_t rows[16] = {};
};
static_assert(sizeof(TileConfig) == 64);

struct alignas(64) TileSums {
  std::int32_t sums[kAmxInputs][16];
};

inline void MemoryBarrier() { __asm__ volatile("" ::: "memory"); }

// For weight tiles of `groups` groups of four elements and n <= 64 inputs.
RML_AMX inline void ConfigureTiles(int groups, std::int64_t n) {
  TileConfig config;
  const auto set = [&config](int tile, std::int64_t rows, int bytes) {
    config.rows[tile] = static_cast<std::uint8_t>(rows);
    config.bytes_per_row[tile] = static_cast<std::uint16_t>(bytes);
  };
  for (int tile = 0; tile < 4; ++tile) {
    const std::int64_t rows = std::min(kTileInputs, n - tile * kTileInputs);
    if (rows > 0) set(tile, rows, 64);
  }
  set(4, kTileInputs, 4 * groups);
  set(5, groups, 64);
  if (n % kTileInputs != 0) set(6, n % kTileInputs, 4 * groups);
  MemoryBarrier();
  _tile_loadconfig(&config);
}

// Tile numbers are part of the instruction, so each needs its own line.
#define RML_TILE_PRODUCT(sum, input)                            \
  _tile_zero(sum);                                              \
  _tile_loadd(input, x + (sum) * kTileInputs * stride, stride); \
  _tile_dpbssd(sum, input, 5);

// out.sums[i][r] = the products of input i and row r over one weight tile.
RML_AMX inline void TileProducts(const void* w, const std::int8_t* x, std::size_t x_bytes,
                                 std::int64_t n, TileSums& out) {
  const auto stride = static_cast<std::ptrdiff_t>(x_bytes);
  _tile_loadd(5, w, 64);
  const std::int64_t full = n / kTileInputs;
  if (full > 0) {
    RML_TILE_PRODUCT(0, 4)
  }
  if (full > 1) {
    RML_TILE_PRODUCT(1, 4)
  }
  if (full > 2) {
    RML_TILE_PRODUCT(2, 4)
  }
  if (full > 3) {
    RML_TILE_PRODUCT(3, 4)
  }
  if (n % kTileInputs != 0) {
    switch (full) {
      case 0:
        RML_TILE_PRODUCT(0, 6)
        break;
      case 1:
        RML_TILE_PRODUCT(1, 6)
        break;
      case 2:
        RML_TILE_PRODUCT(2, 6)
        break;
      default:
        RML_TILE_PRODUCT(3, 6)
        break;
    }
  }
  _tile_stored(0, out.sums[0], 64);
  if (n > kTileInputs) _tile_stored(1, out.sums[kTileInputs], 64);
  if (n > 2 * kTileInputs) _tile_stored(2, out.sums[2 * kTileInputs], 64);
  if (n > 3 * kTileInputs) _tile_stored(3, out.sums[3 * kTileInputs], 64);
}
#undef RML_TILE_PRODUCT

template <class Block>
RML_AMX void LegacyPanelDotsAmx(const std::byte* rows, std::size_t row_bytes, std::int64_t nb,
                                const std::byte* x, std::size_t x_bytes, std::int64_t n,
                                float* out) {
  std::memset(out, 0, static_cast<std::size_t>(n) * kPanelRows * sizeof(float));
  LegacyPanel w;
  TileSums sums[2];
  const auto input = [&](std::int64_t i, std::int64_t b) -> const BlockQ8_0& {
    return Blocks<BlockQ8_0>(x + static_cast<std::size_t>(i) * x_bytes)[b];
  };
  ConfigureTiles(kLegacyGroups, n);
  for (std::int64_t first = 0; first < nb; first += kLegacyBlocks) {
    const int blocks = static_cast<int>(std::min<std::int64_t>(kLegacyBlocks, nb - first));
    PackLegacy<Block, false>(rows, row_bytes, first, blocks, w);
    MemoryBarrier();
    for (int b = 0; b <= blocks; ++b) {
      if (b < blocks) {
        TileProducts(w.q[b], input(0, first + b).qs, x_bytes, n, sums[b % 2]);
      }
      if (b == 0) continue;
      const TileSums& done = sums[(b - 1) % 2];
      const __m512 d = _mm512_load_ps(w.d[b - 1]);
      for (std::int64_t i = 0; i < n; ++i) {
        const __m512 scale = _mm512_mul_ps(d, _mm512_set1_ps(ToF32(input(i, first + b - 1).d)));
        float* o = out + i * static_cast<std::int64_t>(kPanelRows);
        _mm512_storeu_ps(o, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(done.sums[i])),
                                            scale, _mm512_loadu_ps(o)));
      }
    }
  }
  _tile_release();
}

// ---- A few inputs against 16 rows: transposed, not unpacked ---------------
//
// A pass that checks guessed tokens has 2 to 12 inputs. Unpacking a panel costs
// it more than the products do, so only the packed bytes are transposed: 16
// rows by 32 words of 4-bit pairs. A vector of it gives eight elements of every
// row, taken apart by a mask and a shift right where they are multiplied.
// `vpdpbusd` against the inputs' broadcast words advances 16 rows at once, and
// the sums of 4 groups of Q4_K (2 of Q5_K) fit in int16, where one `vpdpwssd`
// scales and adds them. That is about 45 cycles an input and super-block, so
// up to about 8 inputs keep up with weights streaming from memory: checking 7
// guesses takes little longer than one plain pass.
//
// Registers for kFewInputs = 8: 8 sums, 8 totals, one weight vector, one scale,
// two masks.
//
// The inputs are rearranged as well, once for all weights that share them: a
// super-block of every input lies together, 256 aligned bytes each, followed by
// each input's sums of 32 values, its sums of 16 and then its scale.

// Where a batch of n inputs keeps a super-block's sums and scales, and its size.
constexpr std::int64_t kBatchSums = static_cast<std::int64_t>(kSuperBlock) / 32;
constexpr std::int64_t kBatchInputBytes =
    static_cast<std::int64_t>(kSuperBlock) +
    3 * kBatchSums * static_cast<std::int64_t>(sizeof(std::int16_t)) +
    static_cast<std::int64_t>(sizeof(float));

struct BatchBlock {
  std::int8_t* q;        // [n][256]
  std::int16_t* sums;    // [n][8], of 32 values each
  std::int16_t* halves;  // [n][16], of 16 values each
  float* d;              // [n]
};

inline std::int64_t BatchBlockBytes(std::int64_t n) {
  return (n * kBatchInputBytes + 63) / 64 * 64;
}

inline BatchBlock BatchBlockAt(std::byte* batch, std::int64_t n, std::int64_t b) {
  std::byte* p = batch + b * BatchBlockBytes(n);
  std::byte* sums = p + n * static_cast<std::int64_t>(kSuperBlock);
  return {reinterpret_cast<std::int8_t*>(p), reinterpret_cast<std::int16_t*>(sums),
          reinterpret_cast<std::int16_t*>(sums + n * kBatchSums * 2),
          reinterpret_cast<float*>(sums + n * kBatchSums * 6)};
}

RML_AVX512 void QuantizeBatchVnni(const float* x, std::int64_t nb, std::int64_t n, std::int64_t i,
                                  std::byte* batch) {
  BlockQ8_K q;
  for (std::int64_t b = 0; b < nb; ++b) {
    QuantizeQ8_KAvx2(x + b * static_cast<std::int64_t>(kSuperBlock), q);
    const BatchBlock out = BatchBlockAt(batch, n, b);
#pragma GCC unroll 4
    for (int c = 0; c < 4; ++c) {
      _mm512_store_si512(out.q + i * static_cast<std::int64_t>(kSuperBlock) + 64 * c,
                         Load512(q.qs + 64 * c));
    }
    const __m256i sums = _mm256_madd_epi16(Load256(q.bsums), _mm256_set1_epi16(1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out.sums + i * kBatchSums),
                     _mm256_cvtepi32_epi16(sums));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.halves + i * 2 * kBatchSums),
                        Load256(q.bsums));
    out.d[i] = q.d;
  }
}

// What 16 rows' blocks hold besides their elements, a vector a row.
struct alignas(64) RowHeaders {
  std::int16_t mins[4][16][2];         // [pair of 32-value sums][row][sum], not for Q6_K
  std::int16_t scale_pairs[8][16][2];  // [pair of 16-value sums][row][sum], for Q6_K
  float d[16];
  float dmin[16];
};

// Bytes `first` and `second` of every word, as its two int16.
RML_AVX512 inline __m512i BytesToInt16(__m512i words, int first, int second) {
  constexpr int kZero = 0x80;
  const __m512i word_start =
      _mm512_broadcast_i32x4(_mm_setr_epi32(0, 0x04040404, 0x08080808, 0x0C0C0C0C));
  const __m512i pick = _mm512_set1_epi32(first | kZero << 8 | second << 16 | kZero << 24);
  return _mm512_shuffle_epi8(words, _mm512_or_si512(word_start, pick));
}

// Word i of the 16 bytes at each of the 16 pointers, by row, in out[i].
RML_AVX512 inline void TransposeHeaders(const std::byte* const (&rows)[16], __m512i (&out)[4]) {
  __m512i t[4];
#pragma GCC unroll 4
  for (int i = 0; i < 4; ++i) {
    t[i] = _mm512_castsi128_si512(Load128(rows[i]));
    t[i] = _mm512_inserti32x4(t[i], Load128(rows[4 + i]), 1);
    t[i] = _mm512_inserti32x4(t[i], Load128(rows[8 + i]), 2);
    t[i] = _mm512_inserti32x4(t[i], Load128(rows[12 + i]), 3);
  }
  const __m512i a = _mm512_unpacklo_epi32(t[0], t[1]);
  const __m512i b = _mm512_unpackhi_epi32(t[0], t[1]);
  const __m512i c = _mm512_unpacklo_epi32(t[2], t[3]);
  const __m512i d = _mm512_unpackhi_epi32(t[2], t[3]);
  out[0] = _mm512_unpacklo_epi64(a, c);
  out[1] = _mm512_unpackhi_epi64(a, c);
  out[2] = _mm512_unpacklo_epi64(b, d);
  out[3] = _mm512_unpackhi_epi64(b, d);
}

RML_AVX512 inline __m512 HalvesToF32(__m512i words) {
  return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(words));
}

// Fills `out`, and scale[s] with every row's scale s in both int16 of its word.
template <class Block>
RML_AVX512 inline void PackHeaders(const PanelBlocks<Block>& blocks, RowHeaders& out,
                                   __m512i* scale) {
  const std::byte* headers[16];
  __m512i h[4];
  if constexpr (std::is_same_v<Block, BlockQ6_K>) {
    for (int r = 0; r < 16; ++r) {
      headers[r] = reinterpret_cast<const std::byte*>(blocks[r]->scales);
      out.d[r] = ToF32(blocks[r]->d);
    }
    TransposeHeaders(headers, h);
#pragma GCC unroll 16
    for (int k = 0; k < 16; ++k) {
      const __m512i bytes = BytesToInt16(h[k / 4], k % 4, k % 4);
      scale[k] = _mm512_srai_epi16(_mm512_slli_epi16(bytes, 8), 8);
    }
#pragma GCC unroll 8
    for (int j = 0; j < 8; ++j) {
      const __m512i bytes = BytesToInt16(h[j / 2], 2 * (j % 2), 2 * (j % 2) + 1);
      _mm512_store_si512(out.scale_pairs[j], _mm512_srai_epi16(_mm512_slli_epi16(bytes, 8), 8));
    }
  } else {
    // UnpackScalesMins, for all rows at once.
    static_assert(offsetof(Block, dmin) == 2 && offsetof(Block, scales) == 4);
    for (int r = 0; r < 16; ++r) headers[r] = reinterpret_cast<const std::byte*>(blocks[r]);
    TransposeHeaders(headers, h);
    const __m512i low6 = _mm512_set1_epi32(0x3F3F3F3F);
    const __m512i low4 = _mm512_set1_epi32(0x0F0F0F0F);
    const __m512i top2 = _mm512_set1_epi32(0x30303030);
    const __m512i scales_high = _mm512_or_si512(_mm512_and_si512(h[3], low4),
                                                _mm512_and_si512(_mm512_srli_epi32(h[1], 2), top2));
    const __m512i mins_high = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(h[3], 4), low4),
                                              _mm512_and_si512(_mm512_srli_epi32(h[2], 2), top2));
    const __m512i scales[2] = {_mm512_and_si512(h[1], low6), scales_high};
    const __m512i mins[2] = {_mm512_and_si512(h[2], low6), mins_high};
    _mm512_store_ps(out.d, HalvesToF32(h[0]));
    _mm512_store_ps(out.dmin, HalvesToF32(_mm512_srli_epi32(h[0], 16)));
#pragma GCC unroll 8
    for (int k = 0; k < 8; ++k) scale[k] = BytesToInt16(scales[k / 4], k % 4, k % 4);
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
      _mm512_store_si512(out.mins[j], BytesToInt16(mins[j / 2], 2 * (j % 2), 2 * (j % 2) + 1));
    }
  }
}

// Adds input i's 16 dot products with a super-block to its outputs, given the
// scaled sums of its products.
template <class Block>
RML_AVX512 inline void AddBatchBlock(const RowHeaders& w, const BatchBlock& x, std::int64_t i,
                                     __m512i total, float* out) {
  __m512 dot = _mm512_mul_ps(_mm512_cvtepi32_ps(total), _mm512_load_ps(w.d));
  if constexpr (!std::is_same_v<Block, BlockQ6_K>) {
    __m512i offset = _mm512_setzero_si512();
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
      offset = _mm512_dpwssd_epi32(offset, _mm512_load_si512(w.mins[j]),
                                   BroadcastWord(x.sums + i * kBatchSums + 2 * j));
    }
    dot = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(offset), _mm512_load_ps(w.dmin), dot);
  }
  float* o = out + i * static_cast<std::int64_t>(kPanelRows);
  _mm512_storeu_ps(o, _mm512_fmadd_ps(dot, _mm512_set1_ps(x.d[i]), _mm512_loadu_ps(o)));
}

// 32 times the scaled sums of input i: what Q6_K's q - 32 takes off.
RML_AVX512 inline __m512i BiasQ6_K(const RowHeaders& w, const BatchBlock& x, std::int64_t i) {
  __m512i sum = _mm512_setzero_si512();
#pragma GCC unroll 8
  for (int j = 0; j < 8; ++j) {
    sum = _mm512_dpwssd_epi32(sum, _mm512_load_si512(w.scale_pairs[j]),
                              BroadcastWord(x.halves + i * 2 * kBatchSums + 2 * j));
  }
  return _mm512_slli_epi32(sum, 5);
}

constexpr std::int64_t kFewInputs = 8;

// Elements 128 half + 4 (g % 8) to + 3 of sub-block (or pair, for Q6_K) g / 8
// of 16 rows, from the rows' transposed words.
struct alignas(64) PackedPanel {
  RowHeaders rows;
  __m512i scale[16];
  __m512i low[32];   // Words of qs or ql.
  __m512i high[16];  // Words of qh: 8 for Q5_K, 16 for Q6_K.
};

template <class Block>
RML_AVX512 inline void PackTransposed(const PanelBlocks<Block>& blocks, PackedPanel& out) {
  PackHeaders<Block>(blocks, out.rows, out.scale);
  const auto transpose = [](const auto& words, int count, __m512i* to) RML_AVX512 {
    __m512i t[16];
#pragma GCC unroll 16
    for (int r = 0; r < 16; ++r) t[r] = words(r);
    Transpose16(t);
    for (int i = 0; i < count; ++i) to[i] = t[i];
  };
  for (int half = 0; half < 2; ++half) {
    const auto low = [&](int r) RML_AVX512 {
      if constexpr (std::is_same_v<Block, BlockQ6_K>) {
        return Load512(blocks[r]->ql + 64 * half);
      } else {
        return Load512(blocks[r]->qs + 64 * half);
      }
    };
    transpose(low, 16, out.low + 16 * half);
  }
  if constexpr (std::is_same_v<Block, BlockQ5_K>) {
    transpose([&](int r) RML_AVX512 { return _mm512_zextsi256_si512(Load256(blocks[r]->qh)); }, 8,
              out.high);
  } else if constexpr (std::is_same_v<Block, BlockQ6_K>) {
    transpose([&](int r) RML_AVX512 { return Load512(blocks[r]->qh); }, 16, out.high);
  }
}

// Group g of the 32 elements from 32 k on, as unsigned bytes of 16 rows.
template <class Block>
RML_AVX512 inline __m512i UnpackGroup(const PackedPanel& w, int k, int g) {
  const __m512i nibble = _mm512_set1_epi8(0xF);
  if constexpr (std::is_same_v<Block, BlockQ6_K>) {
    const int half = k / 4;
    const int quarter = k % 4;
    const __m512i packed = w.low[16 * half + 8 * (quarter % 2) + g];
    const __m512i h = w.high[8 * half + g];
    const __m512i high = quarter == 0   ? _mm512_slli_epi16(h, 4)
                         : quarter == 1 ? _mm512_slli_epi16(h, 2)
                         : quarter == 2 ? h
                                        : _mm512_srli_epi16(h, 2);
    // (packed & nibble) | (high & 0x30), the masks being disjoint.
    const __m512i low = quarter < 2 ? packed : _mm512_srli_epi16(packed, 4);
    return _mm512_and_si512(_mm512_ternarylogic_epi32(low, high, nibble, 0xE4),
                            _mm512_set1_epi8(0x3F));
  } else {
    const __m512i packed = w.low[8 * (k / 2) + g];
    __m512i q = _mm512_and_si512(k % 2 == 0 ? packed : _mm512_srli_epi16(packed, 4), nibble);
    if constexpr (std::is_same_v<Block, BlockQ5_K>) {
      q = _mm512_mask_add_epi8(
          q, _mm512_test_epi8_mask(w.high[g], _mm512_set1_epi8(static_cast<char>(1 << k))), q,
          _mm512_set1_epi8(16));
    }
    return q;
  }
}

// Adds one super-block's dot products for `kInputs` inputs from `first` on.
template <class Block, int kInputs>
RML_AVX512 void PackedTile(const PackedPanel& w, const BatchBlock& x, std::int64_t first,
                           float* out) {
  constexpr bool kQ6 = std::is_same_v<Block, BlockQ6_K>;
  // Groups whose sums are scaled together.
  constexpr int kRun = std::is_same_v<Block, BlockQ5_K> ? 2 : 4;
  const std::int8_t* q = x.q + first * static_cast<std::int64_t>(kSuperBlock);
  __m512i total[kInputs];
#pragma GCC unroll 8
  for (int i = 0; i < kInputs; ++i) total[i] = _mm512_setzero_si512();
#pragma GCC unroll 1
  for (int k = 0; k < 8; ++k) {
#pragma GCC unroll 4
    for (int run = 0; run < 8 / kRun; ++run) {
      const __m512i scale = w.scale[kQ6 ? 2 * k + run : k];
      __m512i sum[kInputs];
#pragma GCC unroll 8
      for (int i = 0; i < kInputs; ++i) sum[i] = _mm512_setzero_si512();
#pragma GCC unroll 4
      for (int g = run * kRun; g < (run + 1) * kRun; ++g) {
        const __m512i weights = UnpackGroup<Block>(w, k, g);
#pragma GCC unroll 8
        for (int i = 0; i < kInputs; ++i) {
          sum[i] = _mm512_dpbusd_epi32(
              sum[i], weights,
              BroadcastWord(q + i * static_cast<int>(kSuperBlock) + 32 * k + 4 * g));
        }
      }
#pragma GCC unroll 8
      for (int i = 0; i < kInputs; ++i) {
        if constexpr (kQ6) {
          // Too large for int16; the bias comes off with the block's sums.
          const __m512i wide = _mm512_srai_epi32(scale, 16);
          total[i] = _mm512_add_epi32(total[i], _mm512_mullo_epi32(sum[i], wide));
        } else {
          const __m512i low_half = _mm512_and_si512(scale, _mm512_set1_epi32(0xFFFF));
          total[i] = _mm512_dpwssd_epi32(total[i], sum[i], low_half);
        }
      }
    }
  }
#pragma GCC unroll 8
  for (int i = 0; i < kInputs; ++i) {
    if constexpr (kQ6) total[i] = _mm512_sub_epi32(total[i], BiasQ6_K(w.rows, x, first + i));
    AddBatchBlock<Block>(w.rows, x, first + i, total[i], out);
  }
}

template <class Block, int kInputs = static_cast<int>(kFewInputs)>
RML_AVX512 inline void PackedTiles(const PackedPanel& w, const BatchBlock& x, std::int64_t first,
                                   std::int64_t count, float* out) {
  if (count == kInputs) {
    PackedTile<Block, kInputs>(w, x, first, out);
  } else if constexpr (kInputs > 1) {
    PackedTiles<Block, kInputs - 1>(w, x, first, count, out);
  }
}

template <class Block>
RML_AVX512 void PackedPanelDots(const std::byte* rows, std::size_t row_bytes,
                                std::int64_t first_block, std::int64_t nb, const std::byte* batch,
                                std::int64_t n, float* out) {
  if (first_block == 0)
    std::memset(out, 0, static_cast<std::size_t>(n) * kPanelRows * sizeof(float));
  PackedPanel w;
  for (std::int64_t b = first_block; b < nb; ++b) {
    const Block* blocks[kPanelRows];
#pragma GCC unroll 16
    for (std::size_t r = 0; r < kPanelRows; ++r) {
      blocks[r] = Blocks<Block>(rows + r * row_bytes) + b;
    }
    // Half of the fetches at a time; see SpreadPrefetch.
    for (std::size_t r = 0; r < kPanelRows / 2; ++r) PrefetchNextRows(blocks[r], row_bytes);
    PackTransposed<Block>(blocks, w);
    for (std::size_t r = kPanelRows / 2; r < kPanelRows; ++r)
      PrefetchNextRows(blocks[r], row_bytes);
    const BatchBlock x = BatchBlockAt(const_cast<std::byte*>(batch), n, b);
    for (std::int64_t i = 0; i < n; i += kFewInputs) {
      PackedTiles<Block>(w, x, i, std::min(kFewInputs, n - i), out);
    }
  }
}

// ---- AMX for the K-quants: scales folded into the weights ----------------
//
// A sub-block's scale changes every 32 elements (16 for Q6_K), so tiles of raw
// weights would have to be stored and scaled that often, half empty. Here the
// scale is multiplied in first, in two parts that fit bytes, q * scale =
// 2^k high + low. The four tiles of a super-block's low bytes, each 16 rows by
// 64 elements, then add into one tile of sums and the high bytes into another,
// and
//
//   sum(scale * dot(q, x)) = 2^k * sum(high x) + sum(low x)
//
// exactly: 256 products of at most 255 * 127 stay far inside int32. Only two
// vectors of sums per input and super-block are left to combine.
//
// Q4_K and Q5_K split the 6-bit scale, low = q (scale % 8) and high =
// q (scale / 8). Both are at most 31 * 7, so a 16-bit multiply does two bytes
// at once without a carry between them. Q6_K, whose q - 32 and scale have
// signs, splits the product at k = 8.
//
// Rows are transposed while still packed, so one 16 x 16 word transpose moves
// 128 4-bit weights a row, and each block fetches the one 16 rows on. Then
// rearranging keeps up with memory, and a pass over a few inputs costs little
// more than a pass over one.
//
// Tiles: 0 and 1 low sums, 2 and 3 high sums, 4 and 5 inputs, 6 low and 7 high
// weights. Two groups of 16 inputs go through together, so every tile loaded is
// used twice. A vector load that follows a tile store of the same bytes waits
// for it, so a group's sums are combined once the next group's products are
// under way, and stay in L1 meanwhile.

constexpr std::int64_t kFoldedInputs = kBatchInputs;
constexpr std::int64_t kFoldedTileInputs = 2 * kTileInputs;

struct alignas(64) FoldedPanel {
  std::uint8_t low[kGroups][64];   // [group][row][element]
  std::uint8_t high[kGroups][64];  // Signed for Q6_K.
  RowHeaders rows;
};

struct alignas(64) FoldedSums {
  std::int32_t low[kFoldedTileInputs][16];
  std::int32_t high[kFoldedTileInputs][16];
};

template <class Block>
constexpr int kFoldShift = std::is_same_v<Block, BlockQ6_K> ? 8 : 3;

// Stores (q - bias) * scale for one group of four elements of 16 rows.
RML_AMX inline void FoldScale(__m512i q, __m512i bias, __m512i scale, int group, FoldedPanel& out) {
  const __m512i low_bytes = _mm512_set1_epi16(0xFF);
  const __m512i even =
      _mm512_mullo_epi16(_mm512_sub_epi16(_mm512_and_si512(q, low_bytes), bias), scale);
  const __m512i odd = _mm512_mullo_epi16(_mm512_sub_epi16(_mm512_srli_epi16(q, 8), bias), scale);
  // 0xE4 takes the first operand where the mask, the third, is set, else the second.
  _mm512_store_si512(out.low[group],
                     _mm512_ternarylogic_epi32(even, _mm512_slli_epi16(odd, 8), low_bytes, 0xE4));
  _mm512_store_si512(out.high[group],
                     _mm512_ternarylogic_epi32(_mm512_srli_epi16(even, 8), odd, low_bytes, 0xE4));
}

template <class Block>
RML_AMX void PackFolded(const PanelBlocks<Block>& blocks, FoldedPanel& out) {
  const __m512i nibble = _mm512_set1_epi8(0xF);
  __m512i scale[8];
  PackHeaders<Block>(blocks, out.rows, scale);
  __m512i scale_low[8];
  __m512i scale_high[8];
#pragma GCC unroll 8
  for (int s = 0; s < 8; ++s) {
    scale_low[s] = _mm512_and_si512(scale[s], _mm512_set1_epi16(7));
    scale_high[s] = _mm512_srli_epi16(scale[s], 3);
  }

  __m512i fifth[8];  // Bit s of byte j is the fifth bit of element 32 s + j.
  if constexpr (std::is_same_v<Block, BlockQ5_K>) {
    __m512i words[16];
#pragma GCC unroll 16
    for (int r = 0; r < 16; ++r) words[r] = _mm512_zextsi256_si512(Load256(blocks[r]->qh));
    Transpose16(words);
    std::copy_n(words, 8, fifth);
  }
  const auto fold = [&](__m512i q, int s, int g) RML_AMX {
    if constexpr (std::is_same_v<Block, BlockQ5_K>) {
      const __m512i bit = _mm512_set1_epi8(static_cast<char>(1 << s));
      q = _mm512_mask_add_epi8(q, _mm512_test_epi8_mask(fifth[g], bit), q, _mm512_set1_epi8(16));
    }
    _mm512_store_si512(out.low[8 * s + g], _mm512_mullo_epi16(q, scale_low[s]));
    _mm512_store_si512(out.high[8 * s + g], _mm512_mullo_epi16(q, scale_high[s]));
  };
  for (int half = 0; half < 2; ++half) {
    __m512i words[16];
#pragma GCC unroll 16
    for (int r = 0; r < 16; ++r) words[r] = Load512(blocks[r]->qs + 64 * half);
    Transpose16(words);
    for (int g = 0; g < 16; ++g) {
      const int s = 4 * half + 2 * (g / 8);
      fold(_mm512_and_si512(words[g], nibble), s, g % 8);
      fold(_mm512_and_si512(_mm512_srli_epi16(words[g], 4), nibble), s + 1, g % 8);
    }
  }
}

template <>
RML_AMX void PackFolded<BlockQ6_K>(const PanelBlocks<BlockQ6_K>& blocks, FoldedPanel& out) {
  const __m512i nibble = _mm512_set1_epi8(0xF);
  const __m512i top = _mm512_set1_epi8(0x30);
  const __m512i bias = _mm512_set1_epi16(32);
  __m512i scale[16];
  PackHeaders<BlockQ6_K>(blocks, out.rows, scale);
  __m512i qh[16];
#pragma GCC unroll 16
  for (int r = 0; r < 16; ++r) qh[r] = Load512(blocks[r]->qh);
  Transpose16(qh);
  for (int half = 0; half < 2; ++half) {
    __m512i ql[16];
#pragma GCC unroll 16
    for (int r = 0; r < 16; ++r) ql[r] = Load512(blocks[r]->ql + 64 * half);
    Transpose16(ql);
    // Quarter k of the half: the low nibbles of ql for k < 2, else the high,
    // with bit pair k of qh above them.
    for (int g = 0; g < 8; ++g) {
      const __m512i h = qh[8 * half + g];
      const __m512i high[4] = {_mm512_slli_epi16(h, 4), _mm512_slli_epi16(h, 2), h,
                               _mm512_srli_epi16(h, 2)};
      for (int k = 0; k < 4; ++k) {
        const __m512i packed = ql[8 * (k % 2) + g];
        const __m512i low = k < 2 ? packed : _mm512_srli_epi16(packed, 4);
        const __m512i q =
            _mm512_or_si512(_mm512_and_si512(low, nibble), _mm512_and_si512(high[k], top));
        FoldScale(q, bias, scale[8 * half + 2 * k + g / 4], 32 * half + 8 * k + g, out);
      }
    }
  }
}

RML_AMX inline void ConfigureFoldedTiles(std::int64_t n) {
  TileConfig config;
  for (int tile = 0; tile < 8; ++tile) {
    const std::int64_t rows = tile >= 6       ? 16
                              : tile % 2 == 0 ? std::min(n, kTileInputs)
                                              : n - kTileInputs;
    if (rows <= 0) continue;
    config.rows[tile] = static_cast<std::uint8_t>(rows);
    config.bytes_per_row[tile] = 64;
  }
  MemoryBarrier();
  _tile_loadconfig(&config);
}

// Fetches the blocks that 16 rows will need for the next panel a few at a time,
// between other work: all at once they would fill the core's 16 line fill
// buffers more than twice over, and it would wait for memory instead of
// multiplying meanwhile.
template <class Block>
class SpreadPrefetch {
 public:
  SpreadPrefetch(const Block* const* blocks, std::size_t row_bytes)
      : blocks_(blocks), row_bytes_(row_bytes) {}

  [[gnu::always_inline]] void Next() {
    constexpr std::size_t kRows = 2;
    if (row_ == kPanelRows) return;
    for (std::size_t r = 0; r < kRows; ++r) PrefetchNextRows(blocks_[row_ + r], row_bytes_);
    row_ += kRows;
  }

 private:
  const Block* const* blocks_;
  std::size_t row_bytes_;
  std::size_t row_ = 0;
};

// The products of n <= 32 inputs with a super-block.
template <bool kSignedHigh, class Prefetch>
RML_AMX inline void FoldedProducts(const FoldedPanel& w, const std::int8_t* x, std::int64_t n,
                                   FoldedSums& out, Prefetch& prefetch) {
  constexpr std::ptrdiff_t stride = kSuperBlock;
  const bool two = n > kTileInputs;
  const std::int8_t* x1 = x + kTileInputs * stride;
  _tile_zero(0);
  _tile_zero(2);
  if (two) {
    _tile_zero(1);
    _tile_zero(3);
  }
#pragma GCC unroll 4
  for (int c = 0; c < 4; ++c) {
    prefetch.Next();
    _tile_loadd(6, w.low[16 * c], 64);
    _tile_loadd(7, w.high[16 * c], 64);
    _tile_loadd(4, x + 64 * c, stride);
    _tile_dpbsud(0, 4, 6);
    if constexpr (kSignedHigh) {
      _tile_dpbssd(2, 4, 7);
    } else {
      _tile_dpbsud(2, 4, 7);
    }
    if (two) {
      _tile_loadd(5, x1 + 64 * c, stride);
      _tile_dpbsud(1, 5, 6);
      if constexpr (kSignedHigh) {
        _tile_dpbssd(3, 5, 7);
      } else {
        _tile_dpbsud(3, 5, 7);
      }
    }
  }
  _tile_stored(0, out.low, 64);
  _tile_stored(2, out.high, 64);
  if (two) {
    _tile_stored(1, out.low + kTileInputs, 64);
    _tile_stored(3, out.high + kTileInputs, 64);
  }
}

// Adds the outputs of inputs [first, end) to `out`. `sums` starts at input
// `sums_first`.
template <class Block>
RML_AMX inline void CombineFolded(const FoldedPanel& w, const BatchBlock& x,
                                  std::int64_t sums_first, std::int64_t first, std::int64_t end,
                                  const FoldedSums& sums, float* out) {
  for (std::int64_t i = first; i < end; ++i) {
    const __m512i total = _mm512_add_epi32(
        _mm512_load_si512(sums.low[i - sums_first]),
        _mm512_slli_epi32(_mm512_load_si512(sums.high[i - sums_first]), kFoldShift<Block>));
    AddBatchBlock<Block>(w.rows, x, i, total, out);
  }
}

template <class Block>
RML_AMX void FoldedPanelDots(const std::byte* rows, std::size_t row_bytes, std::int64_t first_block,
                             std::int64_t nb, const std::byte* batch, std::int64_t n, float* out) {
  if (first_block == 0)
    std::memset(out, 0, static_cast<std::size_t>(n) * kPanelRows * sizeof(float));
  // Every group of inputs has the same size, so the tiles are configured once;
  // the last may repeat a few inputs of the one before.
  const std::int64_t groups = (n + kFoldedTileInputs - 1) / kFoldedTileInputs;
  const std::int64_t group = (n + groups - 1) / groups;
  const auto start = [&](std::int64_t g) { return std::min(g * group, n - group); };
  FoldedPanel w;
  FoldedSums sums[2];
  ConfigureFoldedTiles(group);
  for (std::int64_t b = first_block; b < nb; ++b) {
    const Block* blocks[kPanelRows];
#pragma GCC unroll 16
    for (std::size_t r = 0; r < kPanelRows; ++r) {
      blocks[r] = Blocks<Block>(rows + r * row_bytes) + b;
    }
    SpreadPrefetch<Block> prefetch(blocks, row_bytes);
    prefetch.Next();
    PackFolded<Block>(blocks, w);
    prefetch.Next();
    MemoryBarrier();
    const BatchBlock x = BatchBlockAt(const_cast<std::byte*>(batch), n, b);
    for (std::int64_t g = 0; g <= groups; ++g) {
      if (g < groups) {
        FoldedProducts<std::is_same_v<Block, BlockQ6_K>>(
            w, x.q + start(g) * static_cast<std::int64_t>(kSuperBlock), group, sums[g % 2],
            prefetch);
        MemoryBarrier();
      }
      if (g == 0) continue;
      const std::int64_t from = start(g - 1);
      const std::int64_t end = g < groups ? start(g) : n;
      prefetch.Next();
      const std::int64_t middle = (from + end) / 2;
      CombineFolded<Block>(w, x, from, from, middle, sums[(g - 1) % 2], out);
      prefetch.Next();
      CombineFolded<Block>(w, x, from, middle, end, sums[(g - 1) % 2], out);
    }
  }
  _tile_release();
}

RML_AVX2 void QuantizeQ8_0Avx2(const float* x, BlockQ8_0& out) {
  const __m256 sign = _mm256_set1_ps(-0.0f);
  __m256 amax = _mm256_setzero_ps();
  for (std::size_t i = 0; i < kQuantBlock; i += 8) {
    amax = _mm256_max_ps(amax, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i)));
  }
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, amax);
  float max = 0.0f;
  for (const float lane : lanes) max = lane > max ? lane : max;
  const float d = max / 127.0f;
  out.d = Float16::FromFloat(d);
  const __m256 id = _mm256_set1_ps(d != 0.0f ? 1.0f / d : 0.0f);
  // Truncating after adding the largest float below 0.5 rounds halves away
  // from zero, as std::lround does.
  const __m256 below_half = _mm256_set1_ps(0x1.fffffep-2f);
  __m256i q[4];
#pragma GCC unroll 4
  for (std::size_t j = 0; j < 4; ++j) {
    const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + 8 * j), id);
    q[j] = _mm256_cvttps_epi32(_mm256_add_ps(v, _mm256_or_ps(below_half, _mm256_and_ps(v, sign))));
  }
  const __m256i bytes = _mm256_permutevar8x32_epi32(
      _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3])),
      _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.qs), bytes);
}

// Whether the CPU has AMX and Linux lets this process use its tiles, which it
// grants once for all threads (docs.kernel.org/arch/x86/xstate.html).
bool AmxUsable() {
#if defined(__linux__)
  static const bool usable = [] {
    unsigned a = 0;
    unsigned b = 0;
    unsigned c = 0;
    unsigned d = 0;
    constexpr unsigned kTileAndInt8 = 3U << 24;
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d) == 0 || (d & kTileAndInt8) != kTileAndInt8) {
      return false;
    }
    constexpr long kRequestPermission = 0x1023;  // ARCH_REQ_XCOMP_PERM
    constexpr long kTileData = 18;               // XFEATURE_XTILEDATA
    return syscall(SYS_arch_prctl, kRequestPermission, kTileData) == 0;
  }();
  return usable;
#else
  return false;
#endif
}

template <class Block>
constexpr bool kIsLegacy = std::is_same_v<Block, BlockQ8_0> || std::is_same_v<Block, BlockQ4_0>;

// `n` inputs against 16 rows, without rearranging them. Each output is the same
// to the bit for any n.
template <class Block>
void RowDots(X86Isa isa, GgmlType weight, const std::byte* rows, std::size_t row_bytes,
             std::int64_t cols, const std::byte* x, std::size_t x_bytes, std::int64_t n,
             float* out) {
  const std::int64_t nb = cols / static_cast<std::int64_t>(GgmlBlockElems(weight));
  std::int64_t i = 0;
  const auto input = [&] { return x + static_cast<std::size_t>(i) * x_bytes; };
  const auto output = [&] { return out + i * static_cast<std::int64_t>(kPanelRows); };
  if constexpr (kIsLegacy<Block>) {
    if (isa != X86Isa::kAvx2) {
      for (; i + 4 <= n; i += 4) {
        RowsLegacyVnni<Block, 4>(rows, row_bytes, nb, input(), x_bytes, output());
      }
      for (; i + 2 <= n; i += 2) {
        RowsLegacyVnni<Block, 2>(rows, row_bytes, nb, input(), x_bytes, output());
      }
    }
  }
  for (; i < n; ++i) {
    if (isa == X86Isa::kAvx2) {
      for (std::size_t r = 0; r < kPanelRows; ++r) {
        output()[r] = VecDotX86(isa, weight, rows + r * row_bytes, input(), cols);
      }
    } else if constexpr (kIsLegacy<Block>) {
      RowsLegacyVnni<Block, 1>(rows, row_bytes, nb, input(), x_bytes, output());
    } else {
      RowsKVnni<Block>(rows, row_bytes, nb, input(), output());
    }
  }
}

// Inputs from which rearranging 16 rows costs less than it saves.
constexpr std::int64_t kMinPackedInputs = 4;

template <class Block>
void PanelDotsOf(X86Isa isa, GgmlType weight, const std::byte* rows, std::size_t row_bytes,
                 std::int64_t cols, const std::byte* x, std::size_t x_bytes, std::int64_t n,
                 float* out, bool in_place) {
  const std::int64_t nb = cols / static_cast<std::int64_t>(GgmlBlockElems(weight));
  if (in_place || n < kMinPackedInputs) {
    RowDots<Block>(isa, weight, rows, row_bytes, cols, x, x_bytes, n, out);
  } else if constexpr (kIsLegacy<Block>) {
    if (isa != X86Isa::kAmxInt8) {
      LegacyPanelDots<Block>(isa, rows, row_bytes, nb, x, x_bytes, n, out);
      return;
    }
    for (std::int64_t i = 0; i < n; i += kAmxInputs) {
      LegacyPanelDotsAmx<Block>(rows, row_bytes, nb, x + static_cast<std::size_t>(i) * x_bytes,
                                x_bytes, std::min(kAmxInputs, n - i),
                                out + i * static_cast<std::int64_t>(kPanelRows));
    }
  } else {
    PanelDotsFor<Block>(isa, rows, row_bytes, nb, x, x_bytes, n, out);
  }
}

// Inputs from which folding the scales in for AMX costs less than it saves.
constexpr std::int64_t kMinFoldedInputs = 10;

template <class Block>
void BatchDotsOf(X86Isa isa, const std::byte* rows, std::size_t row_bytes, std::int64_t first_block,
                 std::int64_t nb, const std::byte* batch, std::int64_t n, float* out) {
  if (isa == X86Isa::kAmxInt8 && n >= kMinFoldedInputs) {
    FoldedPanelDots<Block>(rows, row_bytes, first_block, nb, batch, n, out);
  } else {
    PackedPanelDots<Block>(rows, row_bytes, first_block, nb, batch, n, out);
  }
}

}  // namespace

bool Supports(X86Isa isa) {
  switch (isa) {
    case X86Isa::kNone:
      return true;
    case X86Isa::kAvx2:
      return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
             __builtin_cpu_supports("f16c");
    case X86Isa::kAvx512Vnni:
      return Supports(X86Isa::kAvx2) && __builtin_cpu_supports("avx512f") &&
             __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
             __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
    case X86Isa::kAmxInt8:
      return Supports(X86Isa::kAvx512Vnni) && __builtin_cpu_supports("avx512vbmi") && AmxUsable();
  }
  return false;
}

X86Isa BestX86Isa() {
  static const X86Isa best = [] {
    const char* limit = std::getenv("RML_X86_ISA");
    const std::string_view cap = limit == nullptr ? "" : limit;
    if (cap == "none") return X86Isa::kNone;
    if (cap != "avx2" && cap != "avx512" && Supports(X86Isa::kAmxInt8)) return X86Isa::kAmxInt8;
    if (cap != "avx2" && Supports(X86Isa::kAvx512Vnni)) return X86Isa::kAvx512Vnni;
    return Supports(X86Isa::kAvx2) ? X86Isa::kAvx2 : X86Isa::kNone;
  }();
  return best;
}

float VecDotX86(X86Isa isa, GgmlType weight, const std::byte* w, const std::byte* x,
                std::int64_t n) {
  RML_DCHECK(isa != X86Isa::kNone, "no x86 kernels");
  const bool vnni = isa != X86Isa::kAvx2;
  const std::int64_t nb = n / static_cast<std::int64_t>(GgmlBlockElems(weight));
  switch (weight) {
    case GgmlType::kQ8_0:
      return vnni ? DotQ8_0Vnni(w, x, nb) : DotQ8_0Avx2(w, x, nb);
    case GgmlType::kQ4_0:
      return vnni ? DotQ4_0Vnni(w, x, nb) : DotQ4_0Avx2(w, x, nb);
    case GgmlType::kQ4_K:
      return vnni ? DotKVnni<BlockQ4_K>(w, x, nb) : DotWithMinsAvx2<BlockQ4_K>(w, x, nb);
    case GgmlType::kQ5_K:
      return vnni ? DotKVnni<BlockQ5_K>(w, x, nb) : DotWithMinsAvx2<BlockQ5_K>(w, x, nb);
    case GgmlType::kQ6_K:
      return vnni ? DotKVnni<BlockQ6_K>(w, x, nb) : DotQ6_KAvx2(w, x, nb);
    default:
      RML_CHECK(false, "no quantized dot product for this type");
      return 0.0f;
  }
}

bool HasPanelDotsX86(X86Isa isa, GgmlType weight) {
  if (isa == X86Isa::kNone) return false;
  switch (weight) {
    case GgmlType::kQ8_0:
    case GgmlType::kQ4_0:
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
      return true;
    default:
      return false;
  }
}

void PanelDotsX86(X86Isa isa, GgmlType weight, const std::byte* rows, std::size_t row_bytes,
                  std::int64_t cols, const std::byte* x, std::size_t x_bytes, std::int64_t n,
                  float* out, bool in_place) {
  RML_DCHECK(HasPanelDotsX86(isa, weight), "no panel kernel");
  switch (weight) {
    case GgmlType::kQ8_0:
      PanelDotsOf<BlockQ8_0>(isa, weight, rows, row_bytes, cols, x, x_bytes, n, out, in_place);
      break;
    case GgmlType::kQ4_0:
      PanelDotsOf<BlockQ4_0>(isa, weight, rows, row_bytes, cols, x, x_bytes, n, out, in_place);
      break;
    case GgmlType::kQ4_K:
      PanelDotsOf<BlockQ4_K>(isa, weight, rows, row_bytes, cols, x, x_bytes, n, out, in_place);
      break;
    case GgmlType::kQ5_K:
      PanelDotsOf<BlockQ5_K>(isa, weight, rows, row_bytes, cols, x, x_bytes, n, out, in_place);
      break;
    case GgmlType::kQ6_K:
      PanelDotsOf<BlockQ6_K>(isa, weight, rows, row_bytes, cols, x, x_bytes, n, out, in_place);
      break;
    default:
      RML_CHECK(false, "no panel kernel for this type");
  }
}

bool HasBatchDotsX86(X86Isa isa, GgmlType weight) {
  return Supports(isa) && (isa == X86Isa::kAvx512Vnni || isa == X86Isa::kAmxInt8) &&
         (weight == GgmlType::kQ4_K || weight == GgmlType::kQ5_K || weight == GgmlType::kQ6_K);
}

std::size_t BatchBytesX86(std::int64_t cols, std::int64_t n) {
  return static_cast<std::size_t>(cols / static_cast<std::int64_t>(kSuperBlock) *
                                  BatchBlockBytes(n));
}

void QuantizeBatchX86(const float* x, std::int64_t cols, std::int64_t n, std::int64_t i,
                      std::byte* batch) {
  QuantizeBatchVnni(x, cols / static_cast<std::int64_t>(kSuperBlock), n, i, batch);
}

void BatchDotsX86(X86Isa isa, GgmlType weight, const std::byte* rows, std::size_t row_bytes,
                  std::int64_t cols, const std::byte* batch, std::int64_t n, float* out,
                  std::int64_t first_col) {
  RML_DCHECK(n >= 1 && n <= kFoldedInputs, "too many inputs for a batch");
  const std::int64_t nb = cols / static_cast<std::int64_t>(kSuperBlock);
  const std::int64_t first_block = first_col / static_cast<std::int64_t>(kSuperBlock);
  switch (weight) {
    case GgmlType::kQ4_K:
      BatchDotsOf<BlockQ4_K>(isa, rows, row_bytes, first_block, nb, batch, n, out);
      break;
    case GgmlType::kQ5_K:
      BatchDotsOf<BlockQ5_K>(isa, rows, row_bytes, first_block, nb, batch, n, out);
      break;
    case GgmlType::kQ6_K:
      BatchDotsOf<BlockQ6_K>(isa, rows, row_bytes, first_block, nb, batch, n, out);
      break;
    default:
      RML_CHECK(false, "no batch kernel for this type");
  }
}

void QuantizeRowQ8_0Avx2(std::span<const float> src, std::span<BlockQ8_0> dst) {
  for (std::size_t b = 0; b < dst.size(); ++b) {
    QuantizeQ8_0Avx2(src.data() + b * kQuantBlock, dst[b]);
  }
}

void QuantizeRowQ8_KAvx2(std::span<const float> src, std::span<BlockQ8_K> dst) {
  for (std::size_t b = 0; b < dst.size(); ++b) {
    QuantizeQ8_KAvx2(src.data() + b * kSuperBlock, dst[b]);
  }
}

#else

bool Supports(X86Isa isa) { return isa == X86Isa::kNone; }

X86Isa BestX86Isa() { return X86Isa::kNone; }

float VecDotX86(X86Isa, GgmlType, const std::byte*, const std::byte*, std::int64_t) {
  RML_CHECK(false, "no x86 kernels");
  return 0.0f;
}

bool HasPanelDotsX86(X86Isa, GgmlType) { return false; }

void PanelDotsX86(X86Isa, GgmlType, const std::byte*, std::size_t, std::int64_t, const std::byte*,
                  std::size_t, std::int64_t, float*, bool) {
  RML_CHECK(false, "no x86 kernels");
}

bool HasBatchDotsX86(X86Isa, GgmlType) { return false; }

std::size_t BatchBytesX86(std::int64_t, std::int64_t) { return 0; }

void QuantizeBatchX86(const float*, std::int64_t, std::int64_t, std::int64_t, std::byte*) {
  RML_CHECK(false, "no x86 kernels");
}

void BatchDotsX86(X86Isa, GgmlType, const std::byte*, std::size_t, std::int64_t, const std::byte*,
                  std::int64_t, float*, std::int64_t) {
  RML_CHECK(false, "no x86 kernels");
}

void QuantizeRowQ8_0Avx2(std::span<const float>, std::span<BlockQ8_0>) {
  RML_CHECK(false, "no x86 kernels");
}

void QuantizeRowQ8_KAvx2(std::span<const float>, std::span<BlockQ8_K>) {
  RML_CHECK(false, "no x86 kernels");
}

#endif

}  // namespace rml::quant::internal

#include "rml/quant/dot_x86.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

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
#define RML_AMX                                                                 \
  __attribute__((                                                               \
      target("amx-tile,amx-int8,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni," \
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

inline void Prefetch(const std::byte* at, std::size_t bytes) {
  for (std::size_t line = 0; line < bytes; line += 64) {
    _mm_prefetch(reinterpret_cast<const char*>(at + line), _MM_HINT_T0);
  }
}

template <class Block>
inline void PrefetchNextRows(const Block* block, std::size_t row_bytes) {
  Prefetch(reinterpret_cast<const std::byte*>(block) + kPanelRows * row_bytes, sizeof(Block));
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

constexpr std::int64_t kRowInputs = 32;
constexpr std::size_t kRowsAhead = 384;  // Bytes to prefetch ahead in each row.

template <class Block>
RML_AVX512 void RowsLegacyVnni(const std::byte* rows, std::size_t row_bytes, std::int64_t nb,
                               const std::byte* x, float* out) {
  __m512 acc[kRowPairs];
#pragma GCC unroll 8
  for (int p = 0; p < kRowPairs; ++p) acc[p] = _mm512_setzero_ps();
  RowInput in[kRowInputs];
  for (std::int64_t first = 0; first < nb; first += kRowInputs) {
    const std::int64_t blocks = std::min(kRowInputs, nb - first);
    for (std::int64_t b = 0; b < blocks; ++b) {
      const BlockQ8_0& xb = Blocks<BlockQ8_0>(x)[first + b];
      const __m512i q = _mm512_broadcast_i64x4(Load256(xb.qs));
      const __m512i zero = _mm512_setzero_si512();
      _mm512_store_si512(in[b].q, q);
      _mm512_store_si512(
          in[b].start,
          _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(
                                     zero, _mm512_set1_epi8(static_cast<char>(kBias<Block>)), q)));
      in[b].d = ToF32(xb.d);
    }
    for (std::int64_t b = 0; b < blocks; ++b) {
      const __m512i xq = _mm512_load_si512(in[b].q);
      const __m512i start = _mm512_load_si512(in[b].start);
      const __m512 xd = _mm512_set1_ps(in[b].d);
      // Further along the row, and from its end at the start of the next 16.
      std::size_t ahead = kRowsAhead;
      if (static_cast<std::size_t>(first + b) * sizeof(Block) + ahead >= row_bytes) {
        ahead += (kPanelRows - 1) * row_bytes;
      }
#pragma GCC unroll 8
      for (std::size_t p = 0; p < kRowPairs; ++p) {
        const Block* w0 = Blocks<Block>(rows + 2 * p * row_bytes) + first + b;
        const Block* w1 = Blocks<Block>(rows + (2 * p + 1) * row_bytes) + first + b;
        Prefetch(reinterpret_cast<const std::byte*>(w0) + ahead, sizeof(Block));
        Prefetch(reinterpret_cast<const std::byte*>(w1) + ahead, sizeof(Block));
        const __m512i q = _mm512_inserti64x4(_mm512_castsi256_si512(UnpackLegacy<true>(*w0)),
                                             UnpackLegacy<true>(*w1), 1);
        const __m512 d =
            _mm512_insertf32x8(_mm512_set1_ps(ToF32(w0->d)), _mm256_set1_ps(ToF32(w1->d)), 1);
        const __m512 sum = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(start, q, xq));
        acc[p] = _mm512_fmadd_ps(sum, _mm512_mul_ps(d, xd), acc[p]);
      }
    }
  }
  for (std::size_t p = 0; p < kRowPairs; ++p) {
    out[2 * p] = Sum256(_mm512_castps512_ps256(acc[p]));
    out[2 * p + 1] = Sum256(_mm512_extractf32x8_ps(acc[p], 1));
  }
}

// ---- AMX -----------------------------------------------------------------
//
// `tdpbssd` multiplies a tile of up to 16 inputs by a tile of 16 weight rows,
// both 4 bytes an element group, into 16 x 16 int32 sums. A panel's block is
// that weight tile already, and the inputs are read where they are, a row
// apart. Sums are stored and scaled after each 32-element block (16 for Q6_K),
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
  if constexpr (kSignedWeights) {                               \
    _tile_dpbssd(sum, input, 5);                                \
  } else {                                                      \
    _tile_dpbsud(sum, input, 5);                                \
  }

// out.sums[i][r] = the products of input i and row r over one weight tile.
template <bool kSignedWeights>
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
        TileProducts<true>(w.q[b], input(0, first + b).qs, x_bytes, n, sums[b % 2]);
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

template <class Block>
RML_AMX void PanelDotsAmx(const std::byte* rows, std::size_t row_bytes, std::int64_t nb,
                          const std::byte* x, std::size_t x_bytes, std::int64_t n, float* out) {
  constexpr int kSubBlocks = std::is_same_v<Block, BlockQ6_K> ? 16 : 8;
  constexpr int kSubGroups = kGroups / kSubBlocks;
  std::memset(out, 0, static_cast<std::size_t>(n) * kPanelRows * sizeof(float));
  PanelBlock w;
  TileSums sums[2];
  TileSums totals;
  ConfigureTiles(kSubGroups, n);
  for (std::int64_t b = 0; b < nb; ++b) {
    const Block* blocks[kPanelRows];
    for (std::size_t r = 0; r < kPanelRows; ++r) {
      blocks[r] = Blocks<Block>(rows + r * row_bytes) + b;
    }
    PackScales<Block>(blocks, w);
    PackWeightsVnni<Block>(blocks, w);
    MemoryBarrier();
    const std::int8_t* q = Blocks<BlockQ8_K>(x)[b].qs;
    for (int s = 0; s <= kSubBlocks; ++s) {
      if (s < kSubBlocks) {
        TileProducts<false>(w.q[s * kSubGroups], q + 4 * kSubGroups * s, x_bytes, n, sums[s % 2]);
      }
      if (s == 0) continue;
      const TileSums& done = sums[(s - 1) % 2];
      const __m512i scales = _mm512_load_si512(w.scales[s - 1]);
      for (std::int64_t i = 0; i < n; ++i) {
        const __m512i before = s == 1 ? _mm512_setzero_si512() : _mm512_load_si512(totals.sums[i]);
        _mm512_store_si512(
            totals.sums[i],
            _mm512_add_epi32(before, _mm512_mullo_epi32(_mm512_load_si512(done.sums[i]), scales)));
      }
    }
    for (std::int64_t i = 0; i < n; ++i) {
      AddPanelBlock(w, Blocks<BlockQ8_K>(x + static_cast<std::size_t>(i) * x_bytes)[b],
                    _mm512_load_si512(totals.sums[i]),
                    out + i * static_cast<std::int64_t>(kPanelRows));
    }
  }
  _tile_release();
}

// ---- AMX, inputs rearranged ----------------------------------------------
//
// `tdpb*` multiplies tile A, 16 rows of 64 bytes, by tile B, whose vectors hold
// four consecutive elements of each of 16 columns. Either operand may be the
// weights. Here A is the weights, whose rows are in order in the file already,
// and B is the inputs, rearranged once per product rather than once per 16
// weight rows. That leaves so little work per weight that up to 16 inputs cost
// little more than one: the weights still have to come from memory once, and a
// product takes 16 cycles for any number of columns.
//
// The scales of a K-quant's sub-blocks would break a tile into pieces to be
// scaled one by one. Instead each weight is multiplied by its scale before the
// product, exactly, and split into two byte planes, v = low + high * 2^k. A
// super-block of 256 is then 4 tiles in each plane, and its sum is scaled once.
// Q6_K's planes are signed and take in its -32, which leaves no offset.
//
// A sum does not mind the order of its terms, so the elements of a super-block
// are in the order that makes Q4_K, most of a common model, cheapest to split:
// 64 bytes of the file hold elements 0-31, 64-95 in their low nibbles and
// 32-63, 96-127 in their high ones, and each of these is a tile row. Two bytes
// q, of 4 bits, times 4 bits of their scale fit in one 16-bit product, so no
// shuffle is needed.
//
// Q8_0 weights go into tile A from where they lie in the file.
//
// A product has a latency of 52 cycles, and the four of a sum wait for each
// other. Splitting a super-block's 16 rows takes more instructions than the CPU
// looks ahead, so it would not overlap them by itself: rows of the next
// super-block are split between the products of this one, which also gives
// their bytes time to leave the store buffer before a tile loads them. The
// sums of a tile are read only after the next products have started.
//
// Every f32 operation is per weight row and input, in one order, so a result
// does not depend on how many inputs are multiplied together.
//
// Tiles for K-quants, with 32 inputs at a time: 0, 1 sums of the low and high
// planes for the first 16 and 2, 3 for the others; 4, 5 the weights' planes;
// 6, 7 inputs. For Q8_0: 0 sums, 4 weights, 6 inputs, and 2, 7 for the last
// n % 16 inputs.

constexpr std::int64_t kLanes = 16;

struct alignas(64) PackedQ8_K {
  std::int8_t q[4][16][64];           // [quarter][group][input][element]
  std::int16_t sums[4][kLanes][2];    // Of 32 elements: [pair][input][sum].
  std::int16_t sums16[8][kLanes][2];  // Of 16 elements.
  float d[kLanes];
};

struct alignas(64) PackedQ8_0 {
  std::int8_t q[8][64];  // [group][input][element]
  float d[kLanes];
  std::int32_t start[kLanes];  // -128 times the sum: what biased weights add.
};

RML_AVX512 void PackQ8_K(const std::byte* x, std::size_t x_bytes, std::int64_t nb, std::int64_t n,
                         PackedQ8_K* out) {
  for (std::int64_t first = 0; first < n; first += kLanes) {
    const std::int64_t lanes = std::min(kLanes, n - first);
    for (std::int64_t b = 0; b < nb; ++b, ++out) {
      const BlockQ8_K* xs[kLanes];
      for (std::int64_t i = 0; i < lanes; ++i) {
        xs[i] = Blocks<BlockQ8_K>(x + static_cast<std::size_t>(first + i) * x_bytes) + b;
      }
      for (std::int64_t i = 0; i < kLanes; ++i) {
        out->d[i] = i < lanes ? xs[i]->d : 0.0f;
        for (int j = 0; j < 8; ++j) {
          out->sums[j / 2][i][j % 2] =
              i < lanes ? static_cast<std::int16_t>(xs[i]->bsums[2 * j] + xs[i]->bsums[2 * j + 1])
                        : std::int16_t{0};
          out->sums16[j][i][0] = i < lanes ? xs[i]->bsums[2 * j] : std::int16_t{0};
          out->sums16[j][i][1] = i < lanes ? xs[i]->bsums[2 * j + 1] : std::int16_t{0};
        }
      }
      for (int c = 0; c < 4; ++c) {
        __m512i words[16];
        for (int i = 0; i < 16; ++i) {
          words[i] = _mm512_setzero_si512();
          if (i >= lanes) continue;
          const std::int8_t* q = xs[i]->qs + 128 * (c / 2) + 32 * (c % 2);
          words[i] = _mm512_inserti64x4(_mm512_castsi256_si512(Load256(q)), Load256(q + 64), 1);
        }
        Transpose16(words);
        for (int g = 0; g < 16; ++g) _mm512_store_si512(out->q[c][g], words[g]);
      }
    }
  }
}

RML_AVX512 void PackQ8_0(const std::byte* x, std::size_t x_bytes, std::int64_t nb, std::int64_t n,
                         PackedQ8_0* out) {
  for (std::int64_t first = 0; first < n; first += kLanes) {
    const std::int64_t lanes = std::min(kLanes, n - first);
    for (std::int64_t b = 0; b < nb; ++b, ++out) {
      __m256i words[2][8] = {};
#pragma GCC unroll 2
      for (int h = 0; h < 2; ++h) {
#pragma GCC unroll 8
        for (int i = 0; i < 8; ++i) words[h][i] = _mm256_setzero_si256();
      }
      for (std::int64_t i = 0; i < kLanes; ++i) {
        out->d[i] = 0.0f;
        out->start[i] = 0;
        if (i >= lanes) continue;
        const BlockQ8_0& block =
            Blocks<BlockQ8_0>(x + static_cast<std::size_t>(first + i) * x_bytes)[b];
        out->d[i] = ToF32(block.d);
        out->start[i] = -128 * BlockSum(block);
        words[i / 8][i % 8] = Load256(block.qs);
      }
      Transpose8(words[0]);
      Transpose8(words[1]);
      for (int g = 0; g < 8; ++g) {
        _mm512_store_si512(out->q[g],
                           _mm512_inserti64x4(_mm512_castsi256_si512(words[0][g]), words[1][g], 1));
      }
    }
  }
}

// One super-block of 16 weight rows, each weight times its scale, in planes.
struct alignas(64) WeightPlanes {
  std::uint8_t low[4][kPanelRows][64];
  std::uint8_t high[4][kPanelRows][64];
};

struct RowScales {
  float d[kPanelRows];
  float dmin[kPanelRows];
  std::int16_t mins[kPanelRows][4][2];
};

// The bits a plane's sum is shifted by.
template <class Block>
constexpr int kPlaneShift = std::is_same_v<Block, BlockQ4_K>   ? 4
                            : std::is_same_v<Block, BlockQ6_K> ? 7
                                                               : 8;

// Word k of `words`, eight of them repeated in each lane, in the low half, and
// word k + 2 in the high half. One shuffle: broadcasts from two scalars take
// five.
RML_AVX512 inline __m512i TwoScales(__m512i words, int k) {
  const __m512i low = _mm512_set1_epi16(static_cast<short>(0x0100 + 0x0202 * k));
  const __m512i pick =
      _mm512_add_epi8(low, _mm512_setr_epi64(0, 0, 0, 0, 0x0404040404040404, 0x0404040404040404,
                                             0x0404040404040404, 0x0404040404040404));
  return _mm512_shuffle_epi8(words, pick);
}

template <class Block>
RML_AVX512 inline void SplitRow(const Block& w, std::size_t r, WeightPlanes& planes,
                                RowScales& scales) {
  scales.d[r] = ToF32(w.d);
  scales.dmin[r] = ToF32(w.dmin);
  const ScalesMins sm = UnpackScalesMins(w.scales);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(scales.mins[r]),
                   _mm_cvtepu8_epi16(_mm_cvtsi64_si128(static_cast<long long>(sm.mins))));
  const __m512i scale = _mm512_broadcast_i32x4(
      _mm_cvtepu8_epi16(_mm_cvtsi64_si128(static_cast<long long>(sm.scales))));
  if constexpr (std::is_same_v<Block, BlockQ4_K>) {
    const __m512i scale_low = _mm512_and_si512(scale, _mm512_set1_epi16(15));
    const __m512i scale_high = _mm512_srli_epi16(scale, 4);
    const __m512i nibble = _mm512_set1_epi8(15);
#pragma GCC unroll 2
    for (std::size_t h = 0; h < 2; ++h) {
      const __m512i bytes = Load512(w.qs + 64 * h);
      const __m512i q[2] = {_mm512_and_si512(bytes, nibble),
                            _mm512_and_si512(_mm512_srli_epi16(bytes, 4), nibble)};
#pragma GCC unroll 2
      for (std::size_t k = 0; k < 2; ++k) {
        const int first = static_cast<int>(4 * h + k);
        _mm512_store_si512(planes.low[2 * h + k][r],
                           _mm512_mullo_epi16(q[k], TwoScales(scale_low, first)));
        _mm512_store_si512(planes.high[2 * h + k][r],
                           _mm512_mullo_epi16(q[k], TwoScales(scale_high, first)));
      }
    }
  } else {
#pragma GCC unroll 2
    for (std::size_t h = 0; h < 2; ++h) {
      const __m512i first = Unpack(w, static_cast<int>(2 * h));
      const __m512i second = Unpack(w, static_cast<int>(2 * h + 1));
      const __m512i q[2] = {_mm512_shuffle_i64x2(first, second, 0x44),
                            _mm512_shuffle_i64x2(first, second, 0xEE)};
#pragma GCC unroll 2
      for (std::size_t k = 0; k < 2; ++k) {
        const std::size_t c = 2 * h + k;
        const __m512i zero = _mm512_setzero_si512();
        const __m512i scales16 = TwoScales(scale, static_cast<int>(4 * h + k));
        const __m512i a = _mm512_mullo_epi16(_mm512_unpacklo_epi8(q[k], zero), scales16);
        const __m512i b = _mm512_mullo_epi16(_mm512_unpackhi_epi8(q[k], zero), scales16);
        const __m512i byte = _mm512_set1_epi16(0xFF);
        _mm512_store_si512(planes.low[c][r], _mm512_packus_epi16(_mm512_and_si512(a, byte),
                                                                 _mm512_and_si512(b, byte)));
        _mm512_store_si512(planes.high[c][r],
                           _mm512_packus_epi16(_mm512_srli_epi16(a, 8), _mm512_srli_epi16(b, 8)));
      }
    }
  }
}

// The two bytes of each 16-bit word are multiplied apart: a byte in the high
// half of a word, times a scale in the high half of another, is the high half
// of their product.
RML_AVX512 inline void SplitRow(const BlockQ6_K& w, std::size_t r, WeightPlanes& planes,
                                RowScales& scales) {
  scales.d[r] = ToF32(w.d);
  const __m512i high_byte = _mm512_set1_epi16(static_cast<short>(0xFF00));
  const __m512i low_byte = _mm512_set1_epi16(0x00FF);
  const __m512i all_scales =
      _mm512_castsi256_si512(_mm256_slli_epi16(_mm256_cvtepi8_epi16(Load128(w.scales)), 8));
#pragma GCC unroll 4
  for (std::size_t c = 0; c < 4; ++c) {
    // Tile c is elements 32 k to 32 k + 31 and the 32 that lie 64 further on,
    // of half h. The first are low nibbles and bit pair k of the top bits, the
    // others high nibbles and bit pair k + 2.
    const std::size_t h = c / 2;
    const std::size_t k = c % 2;
    const __m512i nibbles = _mm512_rolv_epi32(
        _mm512_broadcast_i64x4(Load256(w.ql + 64 * h + 32 * k)),
        _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 28, 28, 28, 28, 28, 28, 28, 28));
    const __m512i top = _mm512_rolv_epi32(
        _mm512_broadcast_i64x4(Load256(w.qh + 32 * h)),
        k == 0 ? _mm512_setr_epi32(4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0)
               : _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 30, 30, 30, 30, 30, 30, 30, 30));
    // 0xCA: the second where the first is 1, else the third.
    const __m512i bits = _mm512_ternarylogic_epi32(_mm512_set1_epi8(15), nibbles, top, 0xCA);
    const __m512i q =
        _mm512_sub_epi8(_mm512_and_si512(bits, _mm512_set1_epi8(63)), _mm512_set1_epi8(32));
    const auto word = [first = 8 * h + 2 * k](std::size_t lane) {
      return _mm_set1_epi16(static_cast<short>(first + lane));
    };
    const __m512i lanes =
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_setr_m128i(word(0), word(1))),
                           _mm256_setr_m128i(word(4), word(5)), 1);
    const __m512i scale = _mm512_permutexvar_epi16(lanes, all_scales);
    const __m512i even = _mm512_mulhi_epi16(_mm512_slli_epi16(q, 8), scale);
    const __m512i odd = _mm512_mulhi_epi16(_mm512_and_si512(q, high_byte), scale);
    const __m512i low = _mm512_ternarylogic_epi32(low_byte, even, _mm512_slli_epi16(odd, 8), 0xCA);
    _mm512_store_si512(planes.low[c][r], _mm512_and_si512(low, _mm512_set1_epi8(0x7F)));
    _mm512_store_si512(planes.high[c][r],
                       _mm512_ternarylogic_epi32(low_byte, _mm512_srli_epi16(even, 7),
                                                 _mm512_slli_epi16(odd, 1), 0xCA));
  }
}

struct alignas(64) PlaneSums {
  std::int32_t low[kPanelRows][kLanes];
  std::int32_t high[kPanelRows][kLanes];
};

// Tile A of `groups` groups; tiles 2, 3 and 7 for `last` inputs, if any.
RML_AMX inline void ConfigurePackedTiles(int groups, std::int64_t last) {
  TileConfig config;
  const auto set = [&config](int tile, int rows, std::int64_t bytes) {
    config.rows[tile] = static_cast<std::uint8_t>(rows);
    config.bytes_per_row[tile] = static_cast<std::uint16_t>(bytes);
  };
  constexpr int kRows = static_cast<int>(kPanelRows);
  for (const int tile : {0, 1}) set(tile, kRows, 64);
  for (const int tile : {4, 5}) set(tile, kRows, 4 * groups);
  set(6, groups, 64);
  if (last != 0) {
    for (const int tile : {2, 3}) set(tile, kRows, 4 * last);
    set(7, groups, 4 * last);
  }
  MemoryBarrier();
  _tile_loadconfig(&config);
}

#define RML_ADD_PRODUCT(sum, weights, input) \
  if constexpr (kSigned) {                   \
    _tile_dpbssd(sum, weights, input);       \
  } else {                                   \
    _tile_dpbusd(sum, weights, input);       \
  }

// The sums of w with 16 inputs x0 and, unless null, 16 more x1. Calls
// between(c) after the products of quarter c.
template <bool kSigned, class Between>
RML_AMX inline void PlaneProducts(const WeightPlanes& w, const PackedQ8_K* x0, const PackedQ8_K* x1,
                                  PlaneSums (&out)[2], const Between& between) {
  _tile_zero(0);
  _tile_zero(1);
  if (x1 != nullptr) {
    _tile_zero(2);
    _tile_zero(3);
  }
  for (std::size_t c = 0; c < 4; ++c) {
    _tile_loadd(4, w.low[c], 64);
    _tile_loadd(5, w.high[c], 64);
    _tile_loadd(6, x0->q[c], 64);
    RML_ADD_PRODUCT(0, 4, 6)
    RML_ADD_PRODUCT(1, 5, 6)
    if (x1 != nullptr) {
      _tile_loadd(7, x1->q[c], 64);
      RML_ADD_PRODUCT(2, 4, 7)
      RML_ADD_PRODUCT(3, 5, 7)
    }
    between(c);
  }
  _tile_stored(0, out[0].low, 64);
  _tile_stored(1, out[0].high, 64);
  if (x1 != nullptr) {
    _tile_stored(2, out[1].low, 64);
    _tile_stored(3, out[1].high, 64);
  }
}
#undef RML_ADD_PRODUCT

// acc[r][i] += the scaled sums of row r and input i.
template <bool kSigned, int kShift>
RML_AVX512 inline void AddPlaneSums(const PlaneSums& sums, const RowScales& w, const PackedQ8_K& x,
                                    float* acc) {
  const __m512 xd = _mm512_load_ps(x.d);
#pragma GCC unroll 1
  for (std::size_t r = 0; r < kPanelRows; ++r) {
    const __m512i low = _mm512_load_si512(sums.low[r]);
    const __m512i high = _mm512_load_si512(sums.high[r]);
    __m512 dot;
    if constexpr (kSigned) {
      const __m512i total = _mm512_add_epi32(low, _mm512_slli_epi32(high, kShift));
      dot = _mm512_mul_ps(_mm512_cvtepi32_ps(total), _mm512_set1_ps(w.d[r]));
    } else {
      const __m512i total = _mm512_add_epi32(low, _mm512_slli_epi32(high, kShift));
      __m512i offset = _mm512_setzero_si512();
#pragma GCC unroll 4
      for (int j = 0; j < 4; ++j) {
        offset =
            _mm512_dpwssd_epi32(offset, _mm512_load_si512(x.sums[j]), BroadcastWord(w.mins[r][j]));
      }
      dot = _mm512_fmsub_ps(_mm512_cvtepi32_ps(total), _mm512_set1_ps(w.d[r]),
                            _mm512_mul_ps(_mm512_cvtepi32_ps(offset), _mm512_set1_ps(w.dmin[r])));
    }
    float* a = acc + r * kLanes;
    _mm512_store_ps(a, _mm512_fmadd_ps(dot, xd, _mm512_load_ps(a)));
  }
}

// acc[tile][r][i] to out[tile * 16 + i][r], for 16 of the 32 rows.
RML_AVX512 void WriteOutputs(const float* acc, std::int64_t n, float* out) {
  for (std::int64_t first = 0; first < n; first += kLanes, acc += kPanelRows * kLanes) {
    __m512i rows[16];
#pragma GCC unroll 16
    for (std::size_t r = 0; r < 16; ++r) rows[r] = _mm512_load_si512(acc + r * kLanes);
    Transpose16(rows);
    for (std::int64_t i = 0; i < std::min(kLanes, n - first); ++i) {
      _mm512_storeu_si512(out + (first + i) * static_cast<std::int64_t>(kPackedRows),
                          rows[static_cast<std::size_t>(i)]);
    }
  }
}

template <class Block>
RML_AMX void PackedDotsK(const std::byte* rows, std::size_t row_bytes, std::int64_t nb,
                         const PackedQ8_K* x, std::int64_t n, float* out) {
  constexpr bool kSigned = std::is_same_v<Block, BlockQ6_K>;
  const std::int64_t tiles = (n + kLanes - 1) / kLanes;
  alignas(64) float acc[kPackedInputs / kLanes][kPanelRows * kLanes];
  std::memset(acc, 0, static_cast<std::size_t>(tiles) * sizeof(acc[0]));
  WeightPlanes planes[2];
  RowScales scales[3];
  PlaneSums sums[2][2];
  ConfigurePackedTiles(16, kLanes);
  const std::int64_t pairs = (tiles + 1) / 2;
  // Adds up the pair of tiles `i`, counted over all super-blocks.
  const auto add = [&](std::int64_t i) RML_AMX {
    const std::int64_t b = i / pairs;
    const std::int64_t first = 2 * (i % pairs);
    for (std::int64_t t = first; t < std::min(tiles, first + 2); ++t) {
      AddPlaneSums<kSigned, kPlaneShift<Block>>(sums[i % 2][t % 2], scales[b % 3], x[t * nb + b],
                                                acc[t]);
    }
  };
  // A quarter of the rows of super-block b.
  const auto split = [&](std::int64_t b, std::size_t quarter) RML_AMX {
#pragma GCC unroll 4
    for (std::size_t r = 4 * quarter; r < 4 * quarter + 4; ++r) {
      const Block* w = Blocks<Block>(rows + r * row_bytes) + b;
      PrefetchNextRows(w, row_bytes);
      SplitRow(*w, r, planes[b % 2], scales[b % 3]);
    }
    MemoryBarrier();
  };
  for (std::size_t quarter = 0; quarter < 4; ++quarter) split(0, quarter);
  for (std::int64_t b = 0; b < nb; ++b) {
    for (std::int64_t pair = 0; pair < pairs; ++pair) {
      const std::int64_t i = b * pairs + pair;
      const bool split_next = pair == pairs - 1 && b + 1 < nb;
      const PackedQ8_K* x0 = x + 2 * pair * nb + b;
      PlaneProducts<kSigned>(planes[b % 2], x0, 2 * pair + 1 < tiles ? x0 + nb : nullptr,
                             sums[i % 2], [&](std::size_t quarter) RML_AMX {
                               if (split_next) split(b + 1, quarter);
                             });
      MemoryBarrier();
      if (i > 0) add(i - 1);
    }
  }
  add(nb * pairs - 1);
  _tile_release();
  WriteOutputs(acc[0], n, out);
}

RML_AMX void PackedDotsQ8_0(const std::byte* rows, std::size_t row_bytes, std::int64_t nb,
                            const PackedQ8_0* x, std::int64_t n, float* out) {
  const std::int64_t tiles = (n + kLanes - 1) / kLanes;
  alignas(64) float acc[kPackedInputs / kLanes][kPanelRows * kLanes];
  std::memset(acc, 0, static_cast<std::size_t>(tiles) * sizeof(acc[0]));
  alignas(64) std::int32_t sums[2][kPanelRows][kLanes];
  ConfigurePackedTiles(8, n % kLanes);
  const auto weights = [&](std::int64_t b, std::size_t r) {
    return Blocks<BlockQ8_0>(rows + r * row_bytes) + b;
  };
  std::int64_t done = 0;
  const auto add = [&](std::int64_t b, std::int64_t t) RML_AMX {
    const __m512 xd = _mm512_load_ps(x[t * nb + b].d);
    const auto& from = sums[done++ % 2];
    for (std::size_t r = 0; r < kPanelRows; ++r) {
      float* a = acc[t] + r * kLanes;
      const __m512 scale = _mm512_mul_ps(_mm512_set1_ps(ToF32(weights(b, r)->d)), xd);
      _mm512_store_ps(a, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(from[r])), scale,
                                         _mm512_load_ps(a)));
    }
  };
  const auto stride = static_cast<std::ptrdiff_t>(row_bytes);
  for (std::int64_t b = 0; b < nb; ++b) {
    for (std::size_t r = 0; r < kPanelRows; ++r) PrefetchNextRows(weights(b, r), row_bytes);
    _tile_loadd(4, weights(b, 0)->qs, stride);
    for (std::int64_t t = 0; t < tiles; ++t) {
      auto& to = sums[(b * tiles + t) % 2];
      if ((t + 1) * kLanes <= n) {
        _tile_zero(0);
        _tile_loadd(6, x[t * nb + b].q, 64);
        _tile_dpbssd(0, 4, 6);
        _tile_stored(0, to, 64);
      } else {
        _tile_zero(2);
        _tile_loadd(7, x[t * nb + b].q, 64);
        _tile_dpbssd(2, 4, 7);
        _tile_stored(2, to, 64);
      }
      MemoryBarrier();
      if (t > 0) {
        add(b, t - 1);
      } else if (b > 0) {
        add(b - 1, tiles - 1);
      }
    }
  }
  add(nb - 1, tiles - 1);
  _tile_release();
  WriteOutputs(acc[0], n, out);
}

// ---- AVX-512 VNNI, inputs rearranged -------------------------------------
//
// The same inputs as for AMX, against 32 rows rearranged as two panels: a
// vector holds four consecutive elements of every row, and `vpdpbusd` with
// four broadcast activations of one input advances 16 of its outputs. Four
// things make this about twice as fast as the panels above:
//
// - 32 rows are multiplied at a time, so one broadcast serves two products: a
//   broadcast from memory costs a load, of which too few start each cycle.
// - The activations of 16 inputs for one super-block lie together, so they
//   stream in from L2 instead of being picked from 16 places.
// - Rows are transposed as the file has them, two elements to a byte, and
//   unpacked afterwards, which halves the shuffles. The tiles' order of
//   elements allows that. Scales are unpacked for all 16 rows at once.
// - A sub-block's scale is applied by one conversion and one `vfmadd`.
//
// Registers: 16 sums for 8 inputs, two weight vectors and one of activations;
// the 16 totals are partly in memory. `vpdpbusd` takes 5 cycles and starts two
// a cycle, so tiles of fewer inputs keep several sums for each output.

struct alignas(64) PanelWeights {
  std::uint8_t q[4][16][64];       // [quarter][group][row][element]
  float scales[16][16];            // [run of groups with one scale][row]
  std::int16_t offsets[8][16][2];  // [pair of sums][row][sum]
  float d[16];
  float d_offset[16];
};

// Prefetches what a loop over 32 rows, `bytes` of each at a time, reads two
// steps later. The hardware does not follow so many streams, and has room for
// few prefetches at once, so they are spread over a step.
class RowPrefetcher {
 public:
  RowPrefetcher(const std::byte* rows, std::size_t row_bytes)
      : rows_(rows), row_bytes_(row_bytes) {}

  void Start(std::size_t at, std::size_t bytes) {
    Issue(kPackedRows);
    std::size_t ahead = at + 2 * bytes;
    if (ahead >= row_bytes_) ahead += (kPackedRows - 1) * row_bytes_;
    next_ = rows_ + ahead;
    bytes_ = bytes;
    row_ = 0;
  }

  // For the next `rows` rows, if so many are left.
  void Issue(std::size_t rows) {
    for (const std::size_t end = std::min(row_ + rows, kPackedRows); row_ < end; ++row_) {
      Prefetch(next_, bytes_);
      next_ += row_bytes_;
    }
  }

 private:
  const std::byte* rows_;
  std::size_t row_bytes_;
  const std::byte* next_ = nullptr;
  std::size_t bytes_ = 0;
  std::size_t row_ = kPackedRows;
};

// Word m of row r's 16 bytes becomes word r of vector m.
RML_AVX512 inline void TransposeHeaders(const std::byte* first, std::size_t row_bytes,
                                        __m512i (&out)[4]) {
  const auto row = [&](std::size_t r) RML_AVX512 { return Load128(first + r * row_bytes); };
  __m512i z[4];
#pragma GCC unroll 4
  for (std::size_t j = 0; j < 4; ++j) {
    z[j] = _mm512_castsi128_si512(row(j));
    z[j] = _mm512_inserti32x4(z[j], row(j + 4), 1);
    z[j] = _mm512_inserti32x4(z[j], row(j + 8), 2);
    z[j] = _mm512_inserti32x4(z[j], row(j + 12), 3);
  }
  const __m512i a = _mm512_unpacklo_epi32(z[0], z[1]);
  const __m512i b = _mm512_unpackhi_epi32(z[0], z[1]);
  const __m512i c = _mm512_unpacklo_epi32(z[2], z[3]);
  const __m512i d = _mm512_unpackhi_epi32(z[2], z[3]);
  out[0] = _mm512_unpacklo_epi64(a, c);
  out[1] = _mm512_unpackhi_epi64(a, c);
  out[2] = _mm512_unpacklo_epi64(b, d);
  out[3] = _mm512_unpackhi_epi64(b, d);
}

// The f16 values in the low halves of 16 words.
RML_AVX512 inline __m512 HalvesToF32(__m512i words) {
  return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(words));
}

// 64 bytes from each of 16 rows, transposed.
template <class Block>
RML_AVX512 inline void TransposeRows(const Block* first, std::size_t row_bytes, std::size_t offset,
                                     __m512i (&words)[16]) {
  const std::byte* p = reinterpret_cast<const std::byte*>(first) + offset;
#pragma GCC unroll 16
  for (std::size_t r = 0; r < 16; ++r) words[r] = Load512(p + r * row_bytes);
  Transpose16(words);
}

// 32 bytes from each of 16 rows, transposed: 8 vectors.
RML_AVX512 inline void TransposeHalfRows(const std::uint8_t* first, std::size_t row_bytes,
                                         __m512i (&words)[8]) {
  __m256i low[8];
  __m256i high[8];
#pragma GCC unroll 8
  for (std::size_t r = 0; r < 8; ++r) {
    low[r] = Load256(first + r * row_bytes);
    high[r] = Load256(first + (r + 8) * row_bytes);
  }
  Transpose8(low);
  Transpose8(high);
#pragma GCC unroll 8
  for (int g = 0; g < 8; ++g) {
    words[g] = _mm512_inserti64x4(_mm512_castsi256_si512(low[g]), high[g], 1);
  }
}

// The scales and mins of 16 Q4_K or Q5_K rows (see UnpackScalesMins).
template <class Block>
RML_AVX512 inline void PanelHeaders(const Block* first, std::size_t row_bytes, PanelWeights& out) {
  __m512i header[4];
  TransposeHeaders(reinterpret_cast<const std::byte*>(first), row_bytes, header);
  _mm512_store_ps(out.d, HalvesToF32(header[0]));
  _mm512_store_ps(out.d_offset, HalvesToF32(_mm512_srli_epi32(header[0], 16)));
  const __m512i low6 = _mm512_set1_epi8(0x3F);
  const __m512i low4 = _mm512_set1_epi8(0x0F);
  const __m512i top2 = _mm512_set1_epi8(0x30);
  const auto high = [&](__m512i nibbles, __m512i tops) RML_AVX512 {
    return _mm512_or_si512(_mm512_and_si512(nibbles, low4),
                           _mm512_and_si512(_mm512_srli_epi32(tops, 2), top2));
  };
  const __m512i scales[2] = {_mm512_and_si512(header[1], low6), high(header[3], header[1])};
  const __m512i mins[2] = {_mm512_and_si512(header[2], low6),
                           high(_mm512_srli_epi32(header[3], 4), header[2])};
#pragma GCC unroll 8
  for (int run = 0; run < 8; ++run) {
    // Runs 0, 1 of quarter c are its elements' sub-blocks, two apart.
    const int c = run / 2;
    const int sub_block = 4 * (c / 2) + c % 2 + 2 * (run % 2);
    const __m512i bytes =
        _mm512_srli_epi32(scales[sub_block / 4], static_cast<unsigned>(8 * (sub_block % 4)));
    _mm512_store_ps(out.scales[run],
                    _mm512_cvtepi32_ps(_mm512_and_si512(bytes, _mm512_set1_epi32(0xFF))));
  }
  const __m512i pairs[2] = {
      _mm512_set4_epi32(static_cast<int>(0x800D800C), static_cast<int>(0x80098008),
                        static_cast<int>(0x80058004), static_cast<int>(0x80018000)),
      _mm512_set4_epi32(static_cast<int>(0x800F800E), static_cast<int>(0x800B800A),
                        static_cast<int>(0x80078006), static_cast<int>(0x80038002))};
#pragma GCC unroll 4
  for (int j = 0; j < 4; ++j) {
    _mm512_store_si512(out.offsets[j], _mm512_shuffle_epi8(mins[j / 2], pairs[j % 2]));
  }
}

RML_AVX512 inline void PanelHeaders(const BlockQ6_K* first, std::size_t row_bytes,
                                    PanelWeights& out) {
  __m512i header[4];
  const auto* bytes = reinterpret_cast<const std::byte*>(first);
  TransposeHeaders(bytes + offsetof(BlockQ6_K, scales), row_bytes, header);
  alignas(32) std::uint16_t d[16];
  for (std::size_t r = 0; r < 16; ++r) {
    std::memcpy(&d[r], bytes + r * row_bytes + offsetof(BlockQ6_K, d), sizeof(d[r]));
  }
  const __m512 scale = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(d)));
  _mm512_store_ps(out.d, scale);
  _mm512_store_ps(out.d_offset, _mm512_mul_ps(scale, _mm512_set1_ps(32.0f)));
#pragma GCC unroll 16
  for (int run = 0; run < 16; ++run) {
    const int c = run / 4;
    const int sub_block = 8 * (c / 2) + 2 * (c % 2) + run % 2 + 4 * (run % 4 / 2);
    const __m512i top =
        _mm512_slli_epi32(header[sub_block / 4], static_cast<unsigned>(24 - 8 * (sub_block % 4)));
    _mm512_store_ps(out.scales[run], _mm512_cvtepi32_ps(_mm512_srai_epi32(top, 24)));
  }
  const __m512i pairs[2] = {_mm512_set4_epi32(0x0D800C80, 0x09800880, 0x05800480, 0x01800080),
                            _mm512_set4_epi32(0x0F800E80, 0x0B800A80, 0x07800680, 0x03800280)};
#pragma GCC unroll 8
  for (int j = 0; j < 8; ++j) {
    _mm512_store_si512(out.offsets[j],
                       _mm512_srai_epi16(_mm512_shuffle_epi8(header[j / 2], pairs[j % 2]), 8));
  }
}

template <class Block>
RML_AVX512 void PanelBytes(const Block* first, std::size_t row_bytes, PanelWeights& out,
                           RowPrefetcher& prefetcher) {
  const __m512i low4 = _mm512_set1_epi8(0x0F);
  __m512i tops[8];
  if constexpr (std::is_same_v<Block, BlockQ5_K>) TransposeHalfRows(first->qh, row_bytes, tops);
#pragma GCC unroll 2
  for (std::size_t h = 0; h < 2; ++h) {
    prefetcher.Issue(4);
    __m512i words[16];
    TransposeRows(first, row_bytes, offsetof(Block, qs) + 64 * h, words);
#pragma GCC unroll 16
    for (std::size_t g = 0; g < 16; ++g) {
      __m512i q0 = _mm512_and_si512(words[g], low4);
      __m512i q1 = _mm512_and_si512(_mm512_srli_epi16(words[g], 4), low4);
      if constexpr (std::is_same_v<Block, BlockQ5_K>) {
        // Sub-block s has its fifth bits in bit s.
        const auto bit = static_cast<unsigned>(4 * h + 2 * (g / 8));
        const __m512i fifth = _mm512_set1_epi8(0x10);
        const __m512i top = _mm512_srli_epi16(tops[g % 8], bit);
        q0 = _mm512_or_si512(q0, _mm512_and_si512(_mm512_slli_epi16(top, 4), fifth));
        q1 = _mm512_or_si512(q1, _mm512_and_si512(_mm512_slli_epi16(top, 3), fifth));
      }
      _mm512_store_si512(out.q[2 * h][g], q0);
      _mm512_store_si512(out.q[2 * h + 1][g], q1);
    }
  }
}

RML_AVX512 void PanelBytes(const BlockQ6_K* first, std::size_t row_bytes, PanelWeights& out,
                           RowPrefetcher& prefetcher) {
  const __m512i low4 = _mm512_set1_epi8(0x0F);
  const __m512i top2 = _mm512_set1_epi8(0x30);
#pragma GCC unroll 2
  for (std::size_t h = 0; h < 2; ++h) {
    prefetcher.Issue(4);
    __m512i words[16];
    __m512i tops[8];
    TransposeRows(first, row_bytes, offsetof(BlockQ6_K, ql) + 64 * h, words);
    TransposeHalfRows(first->qh + 32 * h, row_bytes, tops);
#pragma GCC unroll 8
    for (std::size_t g = 0; g < 8; ++g) {
      // Low nibbles are the half's elements 0-63, high ones 64-127, and bit
      // pair k of the top bits belongs to elements 32 k to 32 k + 31.
      const auto join = [&](__m512i nibbles, __m512i shifted) RML_AVX512 {
        return _mm512_or_si512(_mm512_and_si512(nibbles, low4), _mm512_and_si512(shifted, top2));
      };
      const __m512i a = words[g];
      const __m512i b = words[g + 8];
      const __m512i t = tops[g];
      auto& first_quarter = out.q[2 * h];
      auto& second_quarter = out.q[2 * h + 1];
      _mm512_store_si512(first_quarter[g], join(a, _mm512_slli_epi16(t, 4)));
      _mm512_store_si512(second_quarter[g], join(b, _mm512_slli_epi16(t, 2)));
      _mm512_store_si512(first_quarter[g + 8], join(_mm512_srli_epi16(a, 4), t));
      _mm512_store_si512(second_quarter[g + 8],
                         join(_mm512_srli_epi16(b, 4), _mm512_srli_epi16(t, 2)));
    }
  }
}

// How many sums a tile keeps for each output, so that at least 10 take turns.
template <int kInputs>
constexpr int kStreams = kInputs > 4   ? 1
                         : kInputs > 2 ? 2
                                       : 8 / kInputs;

// Adds one super-block's products with inputs lane to lane + kInputs - 1 of a
// tile to out[input][row].
template <int kInputs, int kRuns>
RML_AVX512 void PackedTileVnni(const PanelWeights* w, const PackedQ8_K& x, std::size_t lane,
                               RowPrefetcher& prefetcher, float* out) {
  constexpr int kRunGroups = kGroups / kRuns;
  constexpr int kSums = std::min(kStreams<kInputs>, kRunGroups);
  __m512 total[kInputs][2];
#pragma GCC unroll 8
  for (int i = 0; i < kInputs; ++i) total[i][0] = total[i][1] = _mm512_setzero_ps();
  const auto* inputs = &x.q[0][0];
  for (int run = 0; run < kRuns; ++run) {
    if (run % 2 == 0) prefetcher.Issue(kPackedRows / 16);
    __m512i sum[kSums][kInputs][2];
#pragma GCC unroll 8
    for (int s = 0; s < kSums; ++s) {
#pragma GCC unroll 8
      for (int i = 0; i < kInputs; ++i) sum[s][i][0] = sum[s][i][1] = _mm512_setzero_si512();
    }
#pragma GCC unroll 8
    for (int g = 0; g < kRunGroups; g += kSums) {
#pragma GCC unroll 8
      for (int s = 0; s < kSums; ++s) {
        const int group = run * kRunGroups + g + s;
        const __m512i q0 = _mm512_load_si512(&w[0].q[0][0] + group);
        const __m512i q1 = _mm512_load_si512(&w[1].q[0][0] + group);
        const std::int8_t* words = inputs[group] + 4 * lane;
#pragma GCC unroll 8
        for (int i = 0; i < kInputs; ++i) {
          const __m512i word = BroadcastWord(words + 4 * i);
          sum[s][i][0] = _mm512_dpbusd_epi32(sum[s][i][0], q0, word);
          sum[s][i][1] = _mm512_dpbusd_epi32(sum[s][i][1], q1, word);
        }
      }
    }
#pragma GCC unroll 2
    for (int half = 0; half < 2; ++half) {
      const __m512 scale = _mm512_load_ps(w[half].scales[run]);
#pragma GCC unroll 8
      for (int i = 0; i < kInputs; ++i) {
        __m512i all = sum[0][i][half];
#pragma GCC unroll 8
        for (int s = 1; s < kSums; ++s) all = _mm512_add_epi32(all, sum[s][i][half]);
        total[i][half] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(all), scale, total[i][half]);
      }
    }
  }
#pragma GCC unroll 8
  for (int i = 0; i < kInputs; ++i) {
    const std::size_t at = lane + static_cast<std::size_t>(i);
    __m512i offset[2] = {_mm512_setzero_si512(), _mm512_setzero_si512()};
#pragma GCC unroll 8
    for (int j = 0; j < kRuns / 2; ++j) {
      const __m512i pair = BroadcastWord(kRuns == 16 ? x.sums16[j][at] : x.sums[j][at]);
      offset[0] = _mm512_dpwssd_epi32(offset[0], pair, _mm512_load_si512(w[0].offsets[j]));
      offset[1] = _mm512_dpwssd_epi32(offset[1], pair, _mm512_load_si512(w[1].offsets[j]));
    }
    const __m512 d = _mm512_set1_ps(x.d[at]);
#pragma GCC unroll 2
    for (std::size_t half = 0; half < 2; ++half) {
      float* o = out + at * kPackedRows + half * kPanelRows;
      const __m512 shift =
          _mm512_mul_ps(_mm512_cvtepi32_ps(offset[half]), _mm512_load_ps(w[half].d_offset));
      const __m512 dot = _mm512_fmsub_ps(total[i][half], _mm512_load_ps(w[half].d), shift);
      _mm512_storeu_ps(o, _mm512_fmadd_ps(dot, d, _mm512_loadu_ps(o)));
    }
  }
}

// Calls tile<k>(tile, lane) for `n` inputs, 8 at a time and then the rest.
template <class Tile>
inline void ForPackedInputs(std::int64_t n, const Tile& tile) {
  const auto call = [&]<int kInputs>(std::int64_t done) {
    tile(std::integral_constant<int, kInputs>{}, done / kLanes,
         static_cast<std::size_t>(done % kLanes));
  };
  const std::int64_t whole = n / 8 * 8;
  for (std::int64_t done = 0; done < whole; done += 8) call.template operator()<8>(done);
  [&]<std::size_t... kRest>(std::index_sequence<kRest...>) {
    ((n - whole == kRest + 1 ? call.template operator()<kRest + 1>(whole) : void()), ...);
  }(std::make_index_sequence<7>{});
}

template <class Block>
void PackedDotsKVnni(const std::byte* rows, std::size_t row_bytes, std::int64_t nb,
                     const PackedQ8_K* x, std::int64_t n, float* out) {
  constexpr int kRuns = std::is_same_v<Block, BlockQ6_K> ? 16 : 8;
  constexpr auto kStride = static_cast<std::int64_t>(kPackedRows);
  std::memset(out, 0, static_cast<std::size_t>(n) * kPackedRows * sizeof(float));
  PanelWeights w[2];
  RowPrefetcher prefetcher(rows, row_bytes);
  for (std::int64_t b = 0; b < nb; ++b) {
    const std::byte* first = rows + static_cast<std::size_t>(b) * sizeof(Block);
    prefetcher.Start(static_cast<std::size_t>(b) * sizeof(Block), sizeof(Block));
    for (std::size_t half = 0; half < 2; ++half) {
      const auto* blocks = reinterpret_cast<const Block*>(first + half * kPanelRows * row_bytes);
      PanelHeaders(blocks, row_bytes, w[half]);
      PanelBytes(blocks, row_bytes, w[half], prefetcher);
    }
    ForPackedInputs(n, [&](auto inputs, std::int64_t t, std::size_t lane) {
      PackedTileVnni<inputs, kRuns>(w, x[t * nb + b], lane, prefetcher, out + t * kLanes * kStride);
    });
  }
}

// LegacyTileVnni for inputs of one packed tile and 32 rows.
template <int kInputs>
RML_AVX512 void PackedLegacyTile(const LegacyPanel* w, int blocks, const PackedQ8_0* x,
                                 std::size_t lane, float* out) {
  constexpr int kSums = kStreams<kInputs>;
  __m512 acc[kInputs][2];
#pragma GCC unroll 8
  for (int i = 0; i < kInputs; ++i) {
    const float* o = out + (lane + static_cast<std::size_t>(i)) * kPackedRows;
    acc[i][0] = _mm512_loadu_ps(o);
    acc[i][1] = _mm512_loadu_ps(o + kPanelRows);
  }
  for (int b = 0; b < blocks; ++b) {
    __m512i sum[kSums][kInputs][2];
#pragma GCC unroll 8
    for (int i = 0; i < kInputs; ++i) {
      sum[0][i][0] = sum[0][i][1] = BroadcastWord(x[b].start + lane + i);
#pragma GCC unroll 8
      for (int s = 1; s < kSums; ++s) sum[s][i][0] = sum[s][i][1] = _mm512_setzero_si512();
    }
#pragma GCC unroll 8
    for (int g = 0; g < kLegacyGroups; g += kSums) {
#pragma GCC unroll 8
      for (int s = 0; s < kSums; ++s) {
        const __m512i q0 = _mm512_load_si512(w[0].q[b][g + s]);
        const __m512i q1 = _mm512_load_si512(w[1].q[b][g + s]);
        const std::int8_t* words = x[b].q[g + s] + 4 * lane;
#pragma GCC unroll 8
        for (int i = 0; i < kInputs; ++i) {
          const __m512i word = BroadcastWord(words + 4 * i);
          sum[s][i][0] = _mm512_dpbusd_epi32(sum[s][i][0], q0, word);
          sum[s][i][1] = _mm512_dpbusd_epi32(sum[s][i][1], q1, word);
        }
      }
    }
    const __m512 d[2] = {_mm512_load_ps(w[0].d[b]), _mm512_load_ps(w[1].d[b])};
#pragma GCC unroll 8
    for (int i = 0; i < kInputs; ++i) {
      const __m512 dx = _mm512_set1_ps(x[b].d[lane + static_cast<std::size_t>(i)]);
#pragma GCC unroll 2
      for (int half = 0; half < 2; ++half) {
        __m512i all = sum[0][i][half];
#pragma GCC unroll 8
        for (int s = 1; s < kSums; ++s) all = _mm512_add_epi32(all, sum[s][i][half]);
        acc[i][half] =
            _mm512_fmadd_ps(_mm512_cvtepi32_ps(all), _mm512_mul_ps(d[half], dx), acc[i][half]);
      }
    }
  }
#pragma GCC unroll 8
  for (int i = 0; i < kInputs; ++i) {
    float* o = out + (lane + static_cast<std::size_t>(i)) * kPackedRows;
    _mm512_storeu_ps(o, acc[i][0]);
    _mm512_storeu_ps(o + kPanelRows, acc[i][1]);
  }
}

void PackedDotsQ8_0Vnni(const std::byte* rows, std::size_t row_bytes, std::int64_t nb,
                        const PackedQ8_0* x, std::int64_t n, float* out) {
  constexpr auto kStride = static_cast<std::int64_t>(kPackedRows);
  std::memset(out, 0, static_cast<std::size_t>(n) * kPackedRows * sizeof(float));
  LegacyPanel w[2];
  RowPrefetcher prefetcher(rows, row_bytes);
  for (std::int64_t first = 0; first < nb; first += kLegacyBlocks) {
    const int blocks = static_cast<int>(std::min<std::int64_t>(kLegacyBlocks, nb - first));
    const std::size_t bytes = static_cast<std::size_t>(blocks) * sizeof(BlockQ8_0);
    prefetcher.Start(static_cast<std::size_t>(first) * sizeof(BlockQ8_0), bytes);
    for (std::size_t half = 0; half < 2; ++half) {
      prefetcher.Issue(kPackedRows / 4);
      PackLegacy<BlockQ8_0, true>(rows + half * kPanelRows * row_bytes, row_bytes, first, blocks,
                                  w[half]);
    }
    prefetcher.Issue(kPackedRows / 4);
    ForPackedInputs(n, [&](auto inputs, std::int64_t t, std::size_t lane) {
      PackedLegacyTile<inputs>(w, blocks, x + t * nb + first, lane, out + t * kLanes * kStride);
    });
  }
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

// One input against 16 rows, without rearranging them.
template <class Block>
void RowDots(X86Isa isa, GgmlType weight, const std::byte* rows, std::size_t row_bytes,
             std::int64_t cols, const std::byte* x, float* out) {
  const std::int64_t nb = cols / static_cast<std::int64_t>(GgmlBlockElems(weight));
  if (isa == X86Isa::kAvx2) {
    for (std::size_t r = 0; r < kPanelRows; ++r) {
      out[r] = VecDotX86(isa, weight, rows + r * row_bytes, x, cols);
    }
  } else if constexpr (kIsLegacy<Block>) {
    RowsLegacyVnni<Block>(rows, row_bytes, nb, x, out);
  } else {
    RowsKVnni<Block>(rows, row_bytes, nb, x, out);
  }
}

// Inputs from which rearranging 16 rows costs less than it saves.
constexpr std::int64_t kMinPackedInputs = 4;

template <class Block>
void PanelDotsOf(X86Isa isa, GgmlType weight, const std::byte* rows, std::size_t row_bytes,
                 std::int64_t cols, const std::byte* x, std::size_t x_bytes, std::int64_t n,
                 float* out) {
  const std::int64_t nb = cols / static_cast<std::int64_t>(GgmlBlockElems(weight));
  if (n < kMinPackedInputs) {
    for (std::int64_t i = 0; i < n; ++i) {
      RowDots<Block>(isa, weight, rows, row_bytes, cols, x + static_cast<std::size_t>(i) * x_bytes,
                     out + i * static_cast<std::int64_t>(kPanelRows));
    }
  } else if (isa == X86Isa::kAmxInt8) {
    for (std::int64_t i = 0; i < n; i += kAmxInputs) {
      const std::int64_t inputs = std::min(kAmxInputs, n - i);
      const std::byte* xi = x + static_cast<std::size_t>(i) * x_bytes;
      float* oi = out + i * static_cast<std::int64_t>(kPanelRows);
      if constexpr (kIsLegacy<Block>) {
        LegacyPanelDotsAmx<Block>(rows, row_bytes, nb, xi, x_bytes, inputs, oi);
      } else {
        PanelDotsAmx<Block>(rows, row_bytes, nb, xi, x_bytes, inputs, oi);
      }
    }
  } else if constexpr (kIsLegacy<Block>) {
    LegacyPanelDots<Block>(isa, rows, row_bytes, nb, x, x_bytes, n, out);
  } else {
    PanelDotsFor<Block>(isa, rows, row_bytes, nb, x, x_bytes, n, out);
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
      return Supports(X86Isa::kAvx512Vnni) && AmxUsable();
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
                  float* out) {
  RML_DCHECK(HasPanelDotsX86(isa, weight), "no panel kernel");
  switch (weight) {
    case GgmlType::kQ8_0:
      PanelDotsOf<BlockQ8_0>(isa, weight, rows, row_bytes, cols, x, x_bytes, n, out);
      break;
    case GgmlType::kQ4_0:
      PanelDotsOf<BlockQ4_0>(isa, weight, rows, row_bytes, cols, x, x_bytes, n, out);
      break;
    case GgmlType::kQ4_K:
      PanelDotsOf<BlockQ4_K>(isa, weight, rows, row_bytes, cols, x, x_bytes, n, out);
      break;
    case GgmlType::kQ5_K:
      PanelDotsOf<BlockQ5_K>(isa, weight, rows, row_bytes, cols, x, x_bytes, n, out);
      break;
    case GgmlType::kQ6_K:
      PanelDotsOf<BlockQ6_K>(isa, weight, rows, row_bytes, cols, x, x_bytes, n, out);
      break;
    default:
      RML_CHECK(false, "no panel kernel for this type");
  }
}

bool HasPackedDotsX86(X86Isa isa, GgmlType weight) {
  return (isa == X86Isa::kAmxInt8 || isa == X86Isa::kAvx512Vnni) &&
         (weight == GgmlType::kQ8_0 || weight == GgmlType::kQ4_K || weight == GgmlType::kQ5_K ||
          weight == GgmlType::kQ6_K);
}

std::size_t PackedInputBytesX86(X86Isa isa, GgmlType activation, std::int64_t cols,
                                std::int64_t n) {
  if (isa != X86Isa::kAmxInt8 && isa != X86Isa::kAvx512Vnni) return 0;
  const auto tiles = static_cast<std::size_t>((n + kLanes - 1) / kLanes);
  const auto width = static_cast<std::size_t>(cols);
  return activation == GgmlType::kQ8_K ? tiles * (width / kSuperBlock) * sizeof(PackedQ8_K)
                                       : tiles * (width / kQuantBlock) * sizeof(PackedQ8_0);
}

void PackInputsX86(GgmlType activation, const std::byte* x, std::size_t x_bytes, std::int64_t cols,
                   std::int64_t n, std::byte* out) {
  if (activation == GgmlType::kQ8_K) {
    PackQ8_K(x, x_bytes, cols / static_cast<std::int64_t>(kSuperBlock), n,
             reinterpret_cast<PackedQ8_K*>(out));
  } else {
    PackQ8_0(x, x_bytes, cols / static_cast<std::int64_t>(kQuantBlock), n,
             reinterpret_cast<PackedQ8_0*>(out));
  }
}

void PackedDotsX86(X86Isa isa, GgmlType weight, const std::byte* rows, std::size_t row_bytes,
                   std::int64_t cols, const std::byte* packed, std::int64_t n, float* out) {
  RML_DCHECK(n > 0 && n <= kPackedInputs, "too many packed inputs");
  const std::int64_t nb = cols / static_cast<std::int64_t>(GgmlBlockElems(weight));
  const auto* k = reinterpret_cast<const PackedQ8_K*>(packed);
  const auto* legacy = reinterpret_cast<const PackedQ8_0*>(packed);
  if (isa != X86Isa::kAmxInt8) {
    switch (weight) {
      case GgmlType::kQ8_0:
        return PackedDotsQ8_0Vnni(rows, row_bytes, nb, legacy, n, out);
      case GgmlType::kQ4_K:
        return PackedDotsKVnni<BlockQ4_K>(rows, row_bytes, nb, k, n, out);
      case GgmlType::kQ5_K:
        return PackedDotsKVnni<BlockQ5_K>(rows, row_bytes, nb, k, n, out);
      case GgmlType::kQ6_K:
        return PackedDotsKVnni<BlockQ6_K>(rows, row_bytes, nb, k, n, out);
      default:
        RML_CHECK(false, "no packed kernel for this type");
    }
  }
  // A tile holds 16 rows.
  for (std::size_t half = 0; half < 2; ++half) {
    const std::byte* first = rows + half * kPanelRows * row_bytes;
    float* to = out + half * kPanelRows;
    switch (weight) {
      case GgmlType::kQ8_0:
        PackedDotsQ8_0(first, row_bytes, nb, legacy, n, to);
        break;
      case GgmlType::kQ4_K:
        PackedDotsK<BlockQ4_K>(first, row_bytes, nb, k, n, to);
        break;
      case GgmlType::kQ5_K:
        PackedDotsK<BlockQ5_K>(first, row_bytes, nb, k, n, to);
        break;
      case GgmlType::kQ6_K:
        PackedDotsK<BlockQ6_K>(first, row_bytes, nb, k, n, to);
        break;
      default:
        RML_CHECK(false, "no packed kernel for this type");
    }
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
                  std::size_t, std::int64_t, float*) {
  RML_CHECK(false, "no x86 kernels");
}

bool HasPackedDotsX86(X86Isa, GgmlType) { return false; }

std::size_t PackedInputBytesX86(X86Isa, GgmlType, std::int64_t, std::int64_t) { return 0; }

void PackInputsX86(GgmlType, const std::byte*, std::size_t, std::int64_t, std::int64_t,
                   std::byte*) {
  RML_CHECK(false, "no x86 kernels");
}

void PackedDotsX86(X86Isa, GgmlType, const std::byte*, std::size_t, std::int64_t, const std::byte*,
                   std::int64_t, float*) {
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

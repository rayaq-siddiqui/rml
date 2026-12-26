#include "rml/quant/dot_x86.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#include "rml/core/check.h"
#include "rml/quant/blocks.h"
#include "rml/quant/ggml_type.h"

#if defined(__x86_64__)
#include <immintrin.h>

#include "rml/core/dtype.h"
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

// The 32 values of a Q4_0 block as signed bytes: low nibbles first.
RML_AVX2 inline __m256i UnpackQ4_0(const BlockQ4_0& w) {
  const __m128i packed = Load128(w.qs);
  const __m256i nibbles = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
  return _mm256_sub_epi8(_mm256_and_si256(nibbles, _mm256_set1_epi8(0xF)), _mm256_set1_epi8(8));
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

template <class Block, bool kFifthBit>
RML_AVX2 float DotWithMinsAvx2(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const Block* wb = Blocks<Block>(w);
  const BlockQ8_K* xb = Blocks<BlockQ8_K>(x);
  const __m256i low4 = _mm256_set1_epi8(0xF);
  __m256 acc = _mm256_setzero_ps();
  __m256 acc_mins = _mm256_setzero_ps();
  for (std::int64_t b = 0; b < nb; ++b) {
    ScalesMins sm = UnpackScalesMins(wb[b].scales);
    __m256i sum = _mm256_setzero_si256();
    for (int c = 0; c < 4; ++c) {
      const __m256i packed = Load256(wb[b].qs + 32 * c);
      __m256i lo = _mm256_and_si256(packed, low4);
      __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), low4);
      if constexpr (kFifthBit) {
        const __m256i qh = Load256(wb[b].qh);
        lo = _mm256_or_si256(lo, FifthBitAvx2(qh, 2 * c));
        hi = _mm256_or_si256(hi, FifthBitAvx2(qh, 2 * c + 1));
      }
      sum = _mm256_add_epi32(sum, ScaledDotAvx2(lo, xb[b].qs + 64 * c, sm.scales));
      sum = _mm256_add_epi32(sum, ScaledDotAvx2(hi, xb[b].qs + 64 * c + 32, sm.scales >> 8));
      sm.scales >>= 16;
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
  const __m256i low4 = _mm256_set1_epi8(0xF);
  const __m256i top2 = _mm256_set1_epi8(0x30);
  __m256 acc = _mm256_setzero_ps();
  for (std::int64_t b = 0; b < nb; ++b) {
    const __m256i scales = _mm256_cvtepi8_epi16(Load128(wb[b].scales));
    const __m256i offset = _mm256_slli_epi32(_mm256_madd_epi16(scales, Load256(xb[b].bsums)), 5);
    __m256i sum = _mm256_sub_epi32(_mm256_setzero_si256(), offset);
    for (int half = 0; half < 2; ++half) {
      const __m256i ql0 = Load256(wb[b].ql + 64 * half);
      const __m256i ql1 = Load256(wb[b].ql + 64 * half + 32);
      const __m256i qh = Load256(wb[b].qh + 32 * half);
      const __m256i q[4] = {
          _mm256_or_si256(_mm256_and_si256(ql0, low4),
                          _mm256_and_si256(_mm256_slli_epi16(qh, 4), top2)),
          _mm256_or_si256(_mm256_and_si256(ql1, low4),
                          _mm256_and_si256(_mm256_slli_epi16(qh, 2), top2)),
          _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), low4),
                          _mm256_and_si256(qh, top2)),
          _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), low4),
                          _mm256_and_si256(_mm256_srli_epi16(qh, 2), top2)),
      };
      for (int k = 0; k < 4; ++k) {
        const int first = 4 * half + k;
        const __m256i pairs = _mm256_maddubs_epi16(q[k], Load256(xb[b].qs + 32 * first));
        const __m256i scale = _mm256_set_m128i(_mm_set1_epi16(wb[b].scales[2 * first + 1]),
                                               _mm_set1_epi16(wb[b].scales[2 * first]));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, scale));
      }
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

template <class Block, bool kFifthBit>
RML_AVX512 float DotWithMinsVnni(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const Block* wb = Blocks<Block>(w);
  const BlockQ8_K* xb = Blocks<BlockQ8_K>(x);
  const __m512i low4 = _mm512_set1_epi8(0xF);
  const __m512i pairs[4] = {PairIndex(0), PairIndex(1), PairIndex(2), PairIndex(3)};
  __m512 acc = _mm512_setzero_ps();
  __m256 acc_mins = _mm256_setzero_ps();
  for (std::int64_t b = 0; b < nb; ++b) {
    const ScalesMins sm = UnpackScalesMins(wb[b].scales);
    const __m512i scales =
        _mm512_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(sm.scales)));
    __m512i sum = _mm512_setzero_si512();
#pragma GCC unroll 4
    for (int c = 0; c < 4; ++c) {
      const __m256i packed = Load256(wb[b].qs + 32 * c);
      __m512i q = _mm512_and_si512(
          _mm512_inserti64x4(_mm512_castsi256_si512(packed), _mm256_srli_epi16(packed, 4), 1),
          low4);
      if constexpr (kFifthBit) {
        const __m512i qh = _mm512_broadcast_i64x4(Load256(wb[b].qh));
        const __m512i bits =
            _mm512_inserti64x4(_mm512_set1_epi8(static_cast<char>(1 << (2 * c))),
                               _mm256_set1_epi8(static_cast<char>(1 << (2 * c + 1))), 1);
        q = _mm512_mask_add_epi8(q, _mm512_test_epi8_mask(qh, bits), q, _mm512_set1_epi8(16));
      }
      sum = AddScaledDot(sum, q, xb[b].qs + 64 * c, _mm512_permutexvar_epi32(pairs[c], scales));
    }
    acc = _mm512_fmadd_ps(_mm512_set1_ps(xb[b].d * ToF32(wb[b].d)), _mm512_cvtepi32_ps(sum), acc);
    acc_mins = _mm256_fmadd_ps(_mm256_set1_ps(xb[b].d * ToF32(wb[b].dmin)),
                               _mm256_cvtepi32_ps(MinsTimesSums(sm.mins, xb[b])), acc_mins);
  }
  return _mm512_reduce_add_ps(acc) - Sum256(acc_mins);
}

RML_AVX512 float DotQ6_KVnni(const std::byte* w, const std::byte* x, std::int64_t nb) {
  const BlockQ6_K* wb = Blocks<BlockQ6_K>(w);
  const BlockQ8_K* xb = Blocks<BlockQ8_K>(x);
  const __m512i low4 = _mm512_set1_epi8(0xF);
  const __m512i top2 = _mm512_set1_epi8(0x30);
  const __m512i first_scales = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
  __m512 acc = _mm512_setzero_ps();
  for (std::int64_t b = 0; b < nb; ++b) {
    const __m128i scales8 = Load128(wb[b].scales);
    // Zero high halves keep `vpdpwssd` to the products' low halves.
    const __m512i scales =
        _mm512_and_si512(_mm512_cvtepi8_epi32(scales8), _mm512_set1_epi32(0xFFFF));
    const __m256i offset = _mm256_slli_epi32(
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(scales8), Load256(xb[b].bsums)), 5);
    __m512i sum = _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_zextsi256_si512(offset));
#pragma GCC unroll 2
    for (int half = 0; half < 2; ++half) {
      const __m512i ql = Load512(wb[b].ql + 64 * half);
      const __m256i qh = Load256(wb[b].qh + 32 * half);
      // Quarters 0 and 1 keep their top bits in bit pairs 0 and 1 of qh.
      const __m512i high01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(qh, 4)),
                                                _mm256_slli_epi16(qh, 2), 1);
      const __m512i high23 =
          _mm512_inserti64x4(_mm512_castsi256_si512(qh), _mm256_srli_epi16(qh, 2), 1);
      const __m512i q01 =
          _mm512_or_si512(_mm512_and_si512(ql, low4), _mm512_and_si512(high01, top2));
      const __m512i q23 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql, 4), low4),
                                          _mm512_and_si512(high23, top2));
      const std::int8_t* xq = xb[b].qs + 128 * half;
      const __m512i index01 = _mm512_add_epi32(first_scales, _mm512_set1_epi32(8 * half));
      const __m512i index23 = _mm512_add_epi32(first_scales, _mm512_set1_epi32(8 * half + 4));
      sum = AddScaledDot(sum, q01, xq, _mm512_permutexvar_epi32(index01, scales));
      sum = AddScaledDot(sum, q23, xq + 64, _mm512_permutexvar_epi32(index23, scales));
    }
    acc = _mm512_fmadd_ps(_mm512_set1_ps(xb[b].d * ToF32(wb[b].d)), _mm512_cvtepi32_ps(sum), acc);
  }
  return _mm512_reduce_add_ps(acc);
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
  }
  return false;
}

X86Isa BestX86Isa() {
  static const X86Isa best = Supports(X86Isa::kAvx512Vnni) ? X86Isa::kAvx512Vnni
                             : Supports(X86Isa::kAvx2)     ? X86Isa::kAvx2
                                                           : X86Isa::kNone;
  return best;
}

float VecDotX86(X86Isa isa, GgmlType weight, const std::byte* w, const std::byte* x,
                std::int64_t n) {
  RML_DCHECK(isa != X86Isa::kNone, "no x86 kernels");
  const bool vnni = isa == X86Isa::kAvx512Vnni;
  const std::int64_t nb = n / static_cast<std::int64_t>(GgmlBlockElems(weight));
  switch (weight) {
    case GgmlType::kQ8_0:
      return vnni ? DotQ8_0Vnni(w, x, nb) : DotQ8_0Avx2(w, x, nb);
    case GgmlType::kQ4_0:
      return vnni ? DotQ4_0Vnni(w, x, nb) : DotQ4_0Avx2(w, x, nb);
    case GgmlType::kQ4_K:
      return vnni ? DotWithMinsVnni<BlockQ4_K, false>(w, x, nb)
                  : DotWithMinsAvx2<BlockQ4_K, false>(w, x, nb);
    case GgmlType::kQ5_K:
      return vnni ? DotWithMinsVnni<BlockQ5_K, true>(w, x, nb)
                  : DotWithMinsAvx2<BlockQ5_K, true>(w, x, nb);
    case GgmlType::kQ6_K:
      return vnni ? DotQ6_KVnni(w, x, nb) : DotQ6_KAvx2(w, x, nb);
    default:
      RML_CHECK(false, "no quantized dot product for this type");
      return 0.0f;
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

void QuantizeRowQ8_KAvx2(std::span<const float>, std::span<BlockQ8_K>) {
  RML_CHECK(false, "no x86 kernels");
}

#endif

}  // namespace rml::quant::internal

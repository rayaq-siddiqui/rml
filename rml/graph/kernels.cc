#include "rml/graph/kernels.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "rml/core/thread_pool.h"

// Vectorization. Each loop below is compiled for AVX-512, AVX2 and the
// baseline with target_clones (ELF x86-64 only; elsewhere it is one plain
// function) and the dynamic loader picks the best clone. The loops are written
// so GCC and Clang vectorize them without -ffast-math: no calls, no branches
// (selects instead), and reductions spread over kLanes independent
// accumulators, which keeps the rounding order fixed and needs no
// reassociation. The helpers they call are force-inlined into each clone.
// Sanitized builds use the single baseline function: the ifunc resolvers
// behind target_clones run before the ASan and TSan runtimes initialize.
#if defined(__x86_64__) && defined(__ELF__) && !defined(__SANITIZE_ADDRESS__) && \
    !defined(__SANITIZE_THREAD__)
#define RML_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define RML_CLONES
#endif
// For what Clang cannot clone: function templates, and functions that call inline
// library functions, which Clang 18 then fails to emit. It compiles them for the
// baseline instruction set.
#if defined(__clang__)
#define RML_GCC_CLONES
#else
#define RML_GCC_CLONES RML_CLONES
#endif
#define RML_INLINE inline __attribute__((always_inline))

namespace rml::graph::kernels {
namespace {

// Elements per parallel task: enough work (some tens of microseconds) to pay
// for waking the pool's workers.
constexpr std::int64_t kChunk = std::int64_t{1} << 16;
constexpr int kLanes = 16;

// exp by range reduction: x = n ln2 + r with |r| <= ln2 / 2, then a degree-6
// polynomial for e^r (Cephes expf, about 1 ulp) scaled by 2^n built from the
// exponent bits. n is rounded with the 1.5 * 2^23 trick, which vectorizes on
// every x86 level. 2^n is built as 2^(n - 1) * 2 so n = 128 stays in range.
// Inputs below -87.3 give 0 (so exp(-inf) is 0) and inputs past the float
// overflow point give +inf.
RML_INLINE float ExpApprox(float x) {
  const float clamped = std::min(std::max(x, -87.3f), 88.7228391f);
  const float shifted = clamped * 1.44269504088896341f + 12582912.0f;
  const float n = shifted - 12582912.0f;
  const float r = (clamped - n * 0.693359375f) - n * -2.12194440e-4f;
  float p = 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  p = p * r * r + r + 1.0f;
  // n from the low bits of its shifted form, because converting a NaN to an
  // integer is undefined. p carries the NaN to the result.
  const std::uint32_t k =
      std::bit_cast<std::uint32_t>(shifted) - std::bit_cast<std::uint32_t>(12582912.0f);
  const std::uint32_t bits = (k + 126u) << 23;
  const float scaled = p * std::bit_cast<float>(bits) * 2.0f;
  const float high = x > 88.7228391f ? std::numeric_limits<float>::infinity() : scaled;
  return x < -87.3f ? 0.0f : high;
}

// tanh: a Cephes odd polynomial for |x| < 0.625, where 1 - 2 / (e^2x + 1)
// would cancel, and that formula elsewhere. Both are computed and one
// selected, which vectorizes.
RML_INLINE float TanhApprox(float x) {
  const float z = x * x;
  float p = -5.70498872745e-3f;
  p = p * z + 2.06390887954e-2f;
  p = p * z - 5.37397155531e-2f;
  p = p * z + 1.33314422036e-1f;
  p = p * z - 3.33332819422e-1f;
  const float small = std::copysign(p * z * x + x, x);  // The sum loses the sign of -0.
  const float ax = std::abs(x);
  const float big = 1.0f - 2.0f / (ExpApprox(2.0f * ax) + 1.0f);
  const float signed_big = x < 0.0f ? -big : big;
  return ax < 0.625f ? small : signed_big;
}

// erf: an odd polynomial in x (Cephes erff) for |x| < 1, and Abramowitz and
// Stegun 7.1.26, 1 - t (a1 + t (a2 + ...)) e^-x^2 with t = 1 / (1 + p |x|),
// beyond, where its absolute error is below 1.5e-7. Both are computed and one
// selected.
RML_INLINE float ErfApprox(float x) {
  const float z = x * x;
  float s = 7.853861353153693e-5f;
  s = s * z - 8.010193625184903e-4f;
  s = s * z + 5.188327685732524e-3f;
  s = s * z - 2.685381193529856e-2f;
  s = s * z + 1.128358514861418e-1f;
  s = s * z - 3.761262582423300e-1f;
  s = s * z + 1.128379165726710f;
  const float small = s * x;
  const float ax = std::abs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  float y = 1.061405429f;
  y = y * t - 1.453152027f;
  y = y * t + 1.421413741f;
  y = y * t - 0.284496736f;
  y = y * t + 0.254829592f;
  const float e = 1.0f - y * t * ExpApprox(-z);
  const float big = x < 0.0f ? -e : e;
  return ax < 1.0f ? small : big;
}

RML_INLINE float SigmoidApprox(float x) { return 1.0f / (1.0f + ExpApprox(-x)); }

RML_INLINE float GeluTanhApprox(float x) {
  return 0.5f * x * (1.0f + TanhApprox(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

RML_INLINE float GeluErfApprox(float x) {
  return 0.5f * x * (1.0f + ErfApprox(x * 0.70710678118654752f));
}

template <class Fn>
void Chunked(std::int64_t n, ThreadPool& pool, Fn fn) {
  const std::int64_t chunks = (n + kChunk - 1) / kChunk;
  pool.ParallelFor(0, chunks, 1, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t c = begin; c < end; ++c) {
      const std::int64_t lo = c * kChunk;
      fn(lo, std::min(n, lo + kChunk));
    }
  });
}

// Rows in parallel, with enough rows per task to cover about kChunk elements.
template <class Fn>
void RowChunked(std::int64_t rows, std::int64_t n, ThreadPool& pool, Fn fn) {
  const std::int64_t grain = std::max<std::int64_t>(1, kChunk / std::max<std::int64_t>(n, 1));
  pool.ParallelFor(0, rows, grain, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t r = begin; r < end; ++r) fn(r);
  });
}

RML_CLONES void UnaryLoop(Unary op, const float* x, float* y, std::int64_t n) {
  switch (op) {
    case Unary::kNeg:
      for (std::int64_t i = 0; i < n; ++i) y[i] = -x[i];
      return;
    case Unary::kAbs:
      for (std::int64_t i = 0; i < n; ++i) y[i] = std::abs(x[i]);
      return;
    case Unary::kExp:
      for (std::int64_t i = 0; i < n; ++i) y[i] = ExpApprox(x[i]);
      return;
    case Unary::kSqrt:
      for (std::int64_t i = 0; i < n; ++i) y[i] = std::sqrt(x[i]);
      return;
    case Unary::kRsqrt:
      for (std::int64_t i = 0; i < n; ++i) y[i] = 1.0f / std::sqrt(x[i]);
      return;
    case Unary::kTanh:
      for (std::int64_t i = 0; i < n; ++i) y[i] = TanhApprox(x[i]);
      return;
    case Unary::kSigmoid:
      for (std::int64_t i = 0; i < n; ++i) y[i] = SigmoidApprox(x[i]);
      return;
    case Unary::kRelu:
      for (std::int64_t i = 0; i < n; ++i) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
      return;
    case Unary::kSilu:
      for (std::int64_t i = 0; i < n; ++i) y[i] = x[i] * SigmoidApprox(x[i]);
      return;
    case Unary::kErf:
      for (std::int64_t i = 0; i < n; ++i) y[i] = ErfApprox(x[i]);
      return;
    case Unary::kGeluTanh:
      for (std::int64_t i = 0; i < n; ++i) y[i] = GeluTanhApprox(x[i]);
      return;
    case Unary::kGeluErf:
      for (std::int64_t i = 0; i < n; ++i) y[i] = GeluErfApprox(x[i]);
      return;
    case Unary::kSquare:
      for (std::int64_t i = 0; i < n; ++i) y[i] = x[i] * x[i];
      return;
    case Unary::kCube:
      for (std::int64_t i = 0; i < n; ++i) y[i] = x[i] * x[i] * x[i];
      return;
    case Unary::kReciprocal:
      for (std::int64_t i = 0; i < n; ++i) y[i] = 1.0f / x[i];
      return;
    case Unary::kLog:
      for (std::int64_t i = 0; i < n; ++i) y[i] = std::log(x[i]);
      return;
    case Unary::kSin:
      for (std::int64_t i = 0; i < n; ++i) y[i] = std::sin(x[i]);
      return;
    case Unary::kCos:
      for (std::int64_t i = 0; i < n; ++i) y[i] = std::cos(x[i]);
      return;
  }
}

#if defined(__x86_64__)
// The activations above for AVX-512, written out for one reason: a zmm divide
// holds a port for 16 cycles, longer than the rest of a sigmoid. The 14-bit
// reciprocal estimate with one Newton step is good to about 1 ulp and
// pipelines. tanh is computed from expm1, which needs no separate polynomial
// near 0.
#define RML_AVX512 __attribute__((target("avx512f")))

// 1 / d for normal d whose reciprocal is normal.
RML_AVX512 inline __m512 Reciprocal512(__m512 d) {
  const __m512 r = _mm512_rcp14_ps(d);
  return _mm512_fmadd_ps(r, _mm512_fnmadd_ps(d, r, _mm512_set1_ps(1.0f)), r);
}

// x = n ln2 + r with n a multiple of 1/16 and |r| <= ln2 / 32, where a cubic
// gives e^r to 1e-8. Returns 2^f e^r = m + m p for n's fraction f, as m and m p;
// the caller scales by 2^floor(n). kLow adds to m p what m lost to rounding, for
// e^x - 1 near 0.
struct ExpParts {
  __m512 n, m, mp;
};
template <bool kLow>
RML_AVX512 inline ExpParts SplitExp(__m512 x) {
  // Adding 1.5 * 2^19 rounds to a multiple of 1/16 and leaves n's fraction in
  // the low 4 bits, the ones vpermps indexes with.
  const __m512 shift = _mm512_set1_ps(786432.0f);
  const __m512 powers = _mm512_setr_ps(
      1.0f, 1.0442737824274138f, 1.0905077326652577f, 1.1387886347566916f, 1.1892071150027210f,
      1.2418578120734840f, 1.2968395546510096f, 1.3542555469368927f, 1.4142135623730951f,
      1.4768261459394993f, 1.5422108254079407f, 1.6104903319492543f, 1.6817928305074290f,
      1.7562521603732995f, 1.8340080864093424f, 1.9152065613971474f);
  const __m512 t = _mm512_fmadd_ps(x, _mm512_set1_ps(1.44269504088896341f), shift);
  const __m512 n = _mm512_sub_ps(t, shift);
  __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
  r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
  const __m512 m = _mm512_permutexvar_ps(_mm512_castps_si512(t), powers);
  __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.0f / 6), r, _mm512_set1_ps(0.5f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  p = _mm512_mul_ps(p, r);
  if constexpr (!kLow) return {n, m, _mm512_mul_ps(p, m)};
  const __m512 low = _mm512_setr_ps(
      0.0f, 4.83347014e-08f, -1.30775402e-08f, 5.38622214e-08f, 3.79763539e-08f, 4.49683815e-08f,
      -4.01899938e-08f, -1.01233490e-08f, 2.42032342e-08f, -4.50089870e-08f, 8.07090469e-09f,
      9.83621720e-09f, -2.47553273e-08f, -9.23577034e-09f, -1.12392781e-08f, 9.84532845e-09f);
  return {n, m, _mm512_fmadd_ps(p, m, _mm512_permutexvar_ps(_mm512_castps_si512(t), low))};
}

RML_AVX512 inline __m512 Exp512(__m512 x) {
  const ExpParts e = SplitExp<false>(x);
  return _mm512_scalef_ps(_mm512_add_ps(e.m, e.mp), e.n);
}

// The clamps take x second, so that a NaN passes through them.
RML_AVX512 inline __m512 Sigmoid512(__m512 x) {
  const __m512 low = _mm512_set1_ps(-87.0f);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 y = _mm512_min_ps(_mm512_set1_ps(87.0f), _mm512_max_ps(low, x));
  const __m512 e = Exp512(_mm512_sub_ps(_mm512_setzero_ps(), y));
  const __mmask16 keep = _mm512_cmp_ps_mask(x, low, _CMP_NLT_UQ);
  return _mm512_maskz_mov_ps(keep, Reciprocal512(_mm512_add_ps(one, e)));
}

// tanh |x| = t / (t + 2) with t = e^(2 |x|) - 1; past 10 it rounds to 1.
RML_AVX512 inline __m512 Tanh512(__m512 x) {
  const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  const __m512i bits = _mm512_castps_si512(x);
  const __m512 ax = _mm512_castsi512_ps(_mm512_andnot_epi32(sign_bit, bits));
  const __m512 y = _mm512_min_ps(_mm512_set1_ps(10.0f), ax);
  const ExpParts e = SplitExp<true>(_mm512_add_ps(y, y));
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 t = _mm512_add_ps(_mm512_fmsub_ps(e.m, _mm512_scalef_ps(one, e.n), one),
                                 _mm512_scalef_ps(e.mp, e.n));
  const __m512 h = _mm512_mul_ps(t, Reciprocal512(_mm512_add_ps(t, _mm512_set1_ps(2.0f))));
  return _mm512_castsi512_ps(
      _mm512_or_epi32(_mm512_castps_si512(h), _mm512_and_epi32(sign_bit, bits)));
}

RML_AVX512 inline __m512 Erf512(__m512 x) {
  const __m512 z = _mm512_mul_ps(x, x);
  __m512 s = _mm512_set1_ps(7.853861353153693e-5f);
  s = _mm512_fmadd_ps(s, z, _mm512_set1_ps(-8.010193625184903e-4f));
  s = _mm512_fmadd_ps(s, z, _mm512_set1_ps(5.188327685732524e-3f));
  s = _mm512_fmadd_ps(s, z, _mm512_set1_ps(-2.685381193529856e-2f));
  s = _mm512_fmadd_ps(s, z, _mm512_set1_ps(1.128358514861418e-1f));
  s = _mm512_fmadd_ps(s, z, _mm512_set1_ps(-3.761262582423300e-1f));
  s = _mm512_fmadd_ps(s, z, _mm512_set1_ps(1.128379165726710f));
  const __m512 small = _mm512_mul_ps(s, x);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  const __m512i bits = _mm512_castps_si512(x);
  const __m512 ax = _mm512_castsi512_ps(_mm512_andnot_epi32(sign_bit, bits));
  const __m512 far = _mm512_min_ps(_mm512_set1_ps(9.0f), ax);  // erf rounds to 1 long before.
  const __m512 t = Reciprocal512(_mm512_fmadd_ps(_mm512_set1_ps(0.3275911f), far, one));
  __m512 y = _mm512_set1_ps(1.061405429f);
  y = _mm512_fmadd_ps(y, t, _mm512_set1_ps(-1.453152027f));
  y = _mm512_fmadd_ps(y, t, _mm512_set1_ps(1.421413741f));
  y = _mm512_fmadd_ps(y, t, _mm512_set1_ps(-0.284496736f));
  y = _mm512_fmadd_ps(y, t, _mm512_set1_ps(0.254829592f));
  const __m512 e = Exp512(_mm512_fnmadd_ps(far, far, _mm512_setzero_ps()));
  const __m512 big = _mm512_fnmadd_ps(_mm512_mul_ps(y, t), e, one);
  const __m512 signed_big = _mm512_castsi512_ps(
      _mm512_or_epi32(_mm512_castps_si512(big), _mm512_and_epi32(sign_bit, bits)));
  return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(ax, one, _CMP_LT_OQ), signed_big, small);
}

RML_AVX512 inline __m512 GeluTanh512(__m512 x) {
  const __m512 cube = _mm512_mul_ps(_mm512_mul_ps(x, x), x);
  const __m512 inner = _mm512_mul_ps(_mm512_set1_ps(0.7978845608028654f),
                                     _mm512_fmadd_ps(_mm512_set1_ps(0.044715f), cube, x));
  const __m512 half = _mm512_mul_ps(_mm512_set1_ps(0.5f), x);
  return _mm512_mul_ps(half, _mm512_add_ps(_mm512_set1_ps(1.0f), Tanh512(inner)));
}

RML_AVX512 inline __m512 GeluErf512(__m512 x) {
  const __m512 e = Erf512(_mm512_mul_ps(x, _mm512_set1_ps(0.70710678118654752f)));
  const __m512 half = _mm512_mul_ps(_mm512_set1_ps(0.5f), x);
  return _mm512_mul_ps(half, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
}

RML_AVX512 inline __m512 Silu512(__m512 x) { return _mm512_mul_ps(x, Sigmoid512(x)); }

template <__m512 (*Fn)(__m512)>
RML_AVX512 void Map512(const float* x, float* y, std::int64_t n) {
  std::int64_t i = 0;
  for (; i + 16 <= n; i += 16) _mm512_storeu_ps(y + i, Fn(_mm512_loadu_ps(x + i)));
  if (i < n) {
    const auto rest = static_cast<__mmask16>((1u << (n - i)) - 1u);
    _mm512_mask_storeu_ps(y + i, rest, Fn(_mm512_maskz_loadu_ps(rest, x + i)));
  }
}

// Whether `op` has a version here; if so, runs it.
bool UnaryAvx512(Unary op, const float* x, float* y, std::int64_t n) {
  static const bool supported = __builtin_cpu_supports("avx512f");
  if (!supported) return false;
  switch (op) {
    case Unary::kTanh:
      Map512<Tanh512>(x, y, n);
      return true;
    case Unary::kSigmoid:
      Map512<Sigmoid512>(x, y, n);
      return true;
    case Unary::kSilu:
      Map512<Silu512>(x, y, n);
      return true;
    case Unary::kErf:
      Map512<Erf512>(x, y, n);
      return true;
    case Unary::kGeluTanh:
      Map512<GeluTanh512>(x, y, n);
      return true;
    case Unary::kGeluErf:
      Map512<GeluErf512>(x, y, n);
      return true;
    default:
      return false;
  }
}
#endif

void UnaryRun(Unary op, const float* x, float* y, std::int64_t n) {
#if defined(__x86_64__)
  if (UnaryAvx512(op, x, y, n)) return;
#endif
  UnaryLoop(op, x, y, n);
}

RML_INLINE float Apply(Binary op, float a, float b) {
  switch (op) {
    case Binary::kAdd:
      return a + b;
    case Binary::kSub:
      return a - b;
    case Binary::kMul:
      return a * b;
    case Binary::kDiv:
      return a / b;
    case Binary::kMax:
      return a > b ? a : (a == a ? b : a);  // A NaN on either side propagates, as in NumPy.
    case Binary::kMin:
      return a < b ? a : (a == a ? b : a);
  }
  return 0.0f;
}

// One row of a binary op: a and b are either n values or one broadcast value.
template <Binary kOp>
RML_INLINE void BinaryRow(const float* a, bool a_vector, const float* b, bool b_vector, float* y,
                          std::int64_t n) {
  if (a_vector && b_vector) {
    for (std::int64_t j = 0; j < n; ++j) y[j] = Apply(kOp, a[j], b[j]);
  } else if (a_vector) {
    const float bv = *b;
    for (std::int64_t j = 0; j < n; ++j) y[j] = Apply(kOp, a[j], bv);
  } else if (b_vector) {
    const float av = *a;
    for (std::int64_t j = 0; j < n; ++j) y[j] = Apply(kOp, av, b[j]);
  } else {
    const float v = Apply(kOp, *a, *b);
    for (std::int64_t j = 0; j < n; ++j) y[j] = v;
  }
}

template <Binary kOp>
RML_GCC_CLONES void BinaryRows(const float* a, Operand al, const float* b, Operand bl, float* y,
                               std::int64_t r0, std::int64_t r1, std::int64_t n) {
  for (std::int64_t r = r0; r < r1; ++r) {
    const float* ar = al == Operand::kFull ? a + r * n : al == Operand::kColumn ? a + r : a;
    const float* br = bl == Operand::kFull ? b + r * n : bl == Operand::kColumn ? b + r : b;
    const bool a_vector = al == Operand::kFull || al == Operand::kRow;
    const bool b_vector = bl == Operand::kFull || bl == Operand::kRow;
    BinaryRow<kOp>(ar, a_vector, br, b_vector, y + r * n, n);
  }
}

template <Binary kOp>
RML_GCC_CLONES void BinaryTileImpl(const float* a, bool a_vector, const float* b, bool b_vector,
                                   float* y, std::int64_t n) {
  BinaryRow<kOp>(a, a_vector, b, b_vector, y, n);
}

using BinaryRowsFn = void (*)(const float*, Operand, const float*, Operand, float*, std::int64_t,
                              std::int64_t, std::int64_t);

BinaryRowsFn BinaryRowsFor(Binary op) {
  switch (op) {
    case Binary::kAdd:
      return BinaryRows<Binary::kAdd>;
    case Binary::kSub:
      return BinaryRows<Binary::kSub>;
    case Binary::kMul:
      return BinaryRows<Binary::kMul>;
    case Binary::kDiv:
      return BinaryRows<Binary::kDiv>;
    case Binary::kMax:
      return BinaryRows<Binary::kMax>;
    case Binary::kMin:
      return BinaryRows<Binary::kMin>;
  }
  return BinaryRows<Binary::kAdd>;
}

// Sums accumulate in double lanes: a float sum over thousands of terms
// drifts by more than the 1e-5 the graph tests allow, and the float to double
// conversion vectorizes, so the cost is small.
RML_CLONES double RowSum(const float* x, std::int64_t n) {
  double acc[kLanes] = {};
  std::int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (int l = 0; l < kLanes; ++l) acc[l] += static_cast<double>(x[i + l]);
  }
  double s = 0.0;
  for (int l = 0; l < kLanes; ++l) s += acc[l];
  for (; i < n; ++i) s += x[i];
  return s;
}

RML_CLONES float RowMax(const float* x, std::int64_t n) {
  float acc[kLanes];
  for (int l = 0; l < kLanes; ++l) acc[l] = -std::numeric_limits<float>::infinity();
  std::int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (int l = 0; l < kLanes; ++l) acc[l] = x[i + l] > acc[l] ? x[i + l] : acc[l];
  }
  float m = -std::numeric_limits<float>::infinity();
  for (int l = 0; l < kLanes; ++l) m = acc[l] > m ? acc[l] : m;
  for (; i < n; ++i) m = x[i] > m ? x[i] : m;
  return m;
}

RML_CLONES float RowMin(const float* x, std::int64_t n) {
  float acc[kLanes];
  for (int l = 0; l < kLanes; ++l) acc[l] = std::numeric_limits<float>::infinity();
  std::int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (int l = 0; l < kLanes; ++l) acc[l] = x[i + l] < acc[l] ? x[i + l] : acc[l];
  }
  float m = std::numeric_limits<float>::infinity();
  for (int l = 0; l < kLanes; ++l) m = acc[l] < m ? acc[l] : m;
  for (; i < n; ++i) m = x[i] < m ? x[i] : m;
  return m;
}

// y = exp(x - shift), returning the sum of y.
RML_CLONES double ExpShiftedSum(const float* x, float shift, float* y, std::int64_t n) {
  for (std::int64_t j = 0; j < n; ++j) y[j] = ExpApprox(x[j] - shift);
  return RowSum(y, n);
}

RML_CLONES void ScaleShift(const float* x, float shift, float scale, float* y, std::int64_t n) {
  for (std::int64_t j = 0; j < n; ++j) y[j] = (x[j] - shift) * scale;
}

RML_CLONES double SquaredDeviationSum(const float* x, double mean, std::int64_t n) {
  double acc[kLanes] = {};
  std::int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (int l = 0; l < kLanes; ++l) {
      const double d = static_cast<double>(x[i + l]) - mean;
      acc[l] += d * d;
    }
  }
  double s = 0.0;
  for (int l = 0; l < kLanes; ++l) s += acc[l];
  for (; i < n; ++i) s += (x[i] - mean) * (x[i] - mean);
  return s;
}

// (x - mean) * inv with the mean split into a float and its rounding
// residual: a row with a tiny spread has a large inv, which would magnify the
// rounding of a float mean.
RML_CLONES void Normalize(const float* x, float mean, float residual, float inv,
                          const float* weight, const float* bias, float* y, std::int64_t n) {
  if (weight == nullptr) {
    for (std::int64_t j = 0; j < n; ++j) y[j] = ((x[j] - mean) - residual) * inv;
  } else {
    for (std::int64_t j = 0; j < n; ++j) {
      y[j] = ((x[j] - mean) - residual) * inv * weight[j] + bias[j];
    }
  }
}

double RefUnary(Unary op, double x) {
  switch (op) {
    case Unary::kNeg:
      return -x;
    case Unary::kAbs:
      return std::abs(x);
    case Unary::kExp:
      return std::exp(x);
    case Unary::kLog:
      return std::log(x);
    case Unary::kSqrt:
      return std::sqrt(x);
    case Unary::kRsqrt:
      return 1.0 / std::sqrt(x);
    case Unary::kTanh:
      return std::tanh(x);
    case Unary::kSigmoid:
      return 1.0 / (1.0 + std::exp(-x));
    case Unary::kRelu:
      return x > 0 ? x : 0;
    case Unary::kSilu:
      return x / (1.0 + std::exp(-x));
    case Unary::kErf:
      return std::erf(x);
    case Unary::kGeluTanh:
      return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
    case Unary::kGeluErf:
      return 0.5 * x * (1.0 + std::erf(x * 0.70710678118654752));
    case Unary::kSin:
      return std::sin(x);
    case Unary::kCos:
      return std::cos(x);
    case Unary::kSquare:
      return x * x;
    case Unary::kCube:
      return x * x * x;
    case Unary::kReciprocal:
      return 1.0 / x;
  }
  return 0;
}

double RefBinary(Binary op, double a, double b) {
  switch (op) {
    case Binary::kAdd:
      return a + b;
    case Binary::kSub:
      return a - b;
    case Binary::kMul:
      return a * b;
    case Binary::kDiv:
      return a / b;
    case Binary::kMax:
      return std::isnan(a) || std::isnan(b) ? NAN : std::max(a, b);
    case Binary::kMin:
      return std::isnan(a) || std::isnan(b) ? NAN : std::min(a, b);
  }
  return 0;
}

float At(const float* p, Operand layout, std::int64_t r, std::int64_t j, std::int64_t n) {
  switch (layout) {
    case Operand::kFull:
      return p[r * n + j];
    case Operand::kRow:
      return p[j];
    case Operand::kColumn:
      return p[r];
    case Operand::kScalar:
      return p[0];
  }
  return 0;
}

// y[ox] = max(y[ox], in[ox stride]) with NaN propagating, or y[ox] += in[ox stride].
template <bool kMax>
RML_INLINE void PoolTap(const float* __restrict in, std::int64_t stride, float* __restrict y,
                        std::int64_t ow) {
  for (std::int64_t ox = 0; ox < ow; ++ox) {
    const float v = in[ox * stride];
    const float acc = y[ox];
    y[ox] = kMax ? (((v > acc) | (v != v)) ? v : acc) : acc + v;
  }
}

template <bool kMax>
RML_INLINE void PoolRowImpl(const float* x, std::int64_t w, std::int64_t k, std::int64_t stride,
                            std::int64_t ow, float* y) {
  for (std::int64_t ox = 0; ox < ow; ++ox) y[ox] = kMax ? x[ox * stride] : 0.0f;
  for (std::int64_t t = kMax ? 1 : 0; t < k * k; ++t) {
    const float* in = x + (t / k) * w + t % k;
    // Constant strides let the compiler turn the strided read into shuffles.
    if (stride == 2) {
      PoolTap<kMax>(in, 2, y, ow);
    } else if (stride == 1) {
      PoolTap<kMax>(in, 1, y, ow);
    } else {
      PoolTap<kMax>(in, stride, y, ow);
    }
  }
  if (!kMax) {
    const float scale = 1.0f / static_cast<float>(k * k);
    for (std::int64_t ox = 0; ox < ow; ++ox) y[ox] *= scale;
  }
}

// One output row of a k x k window reduction over a plane; x is the window's
// top-left row. The window taps are the outer loop, so the inner one runs
// along the row and vectorizes; reducing one window at a time instead branches
// on the data, and random inputs mispredict.
RML_CLONES void PoolRow(const float* x, std::int64_t w, std::int64_t k, std::int64_t stride,
                        std::int64_t ow, bool max, float* y) {
  if (max) {
    PoolRowImpl<true>(x, w, k, stride, ow, y);
  } else {
    PoolRowImpl<false>(x, w, k, stride, ow, y);
  }
}

#if defined(__x86_64__)
// Max pooling with stride 1 or 2, masked so that rows shorter than a vector
// (14 or 7 outputs deep in a CNN) do not fall to a scalar tail. For stride 2,
// each tap takes the even elements of two adjacent vectors.
__attribute__((target("avx512f"))) void MaxPoolRowAvx512(const float* x, std::int64_t w,
                                                         std::int64_t k, std::int64_t stride,
                                                         std::int64_t ow, float* y) {
  const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  for (std::int64_t ox = 0; ox < ow; ox += 16) {
    const std::int64_t n = std::min<std::int64_t>(16, ow - ox);
    const std::uint32_t out_mask = (1u << n) - 1u;
    // Inputs 0 .. stride (n - 1) are read; nothing past the last window.
    const std::int64_t reads = stride * (n - 1) + 1;
    const auto in_mask = static_cast<std::uint32_t>((std::uint64_t{1} << reads) - 1u);
    const auto lo = static_cast<__mmask16>(in_mask & 0xffffu);
    const auto hi = static_cast<__mmask16>(in_mask >> 16);
    __m512 acc = _mm512_set1_ps(-INFINITY);
    for (std::int64_t i = 0; i < k; ++i) {
      for (std::int64_t j = 0; j < k; ++j) {
        const float* in = x + i * w + ox * stride + j;
        __m512 v = _mm512_maskz_loadu_ps(lo, in);
        if (stride == 2) {
          v = _mm512_permutex2var_ps(v, even, _mm512_maskz_loadu_ps(hi, in + 16));
        }
        // max_ps returns its second operand when either is NaN, which keeps a
        // NaN in acc; put back a NaN in v.
        const __mmask16 nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
        acc = _mm512_mask_mov_ps(_mm512_max_ps(v, acc), nan, v);
      }
    }
    _mm512_mask_storeu_ps(y + ox, static_cast<__mmask16>(out_mask), acc);
  }
}
#endif

}  // namespace

RML_CLONES void Gather(const float* __restrict x, const std::int32_t* __restrict index,
                       float* __restrict y, std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i) y[i] = x[index[i]];
}

RML_CLONES bool IndicesInRange(const std::int32_t* index, std::int64_t n, std::int64_t size) {
  std::int32_t lo = 0;
  std::int32_t hi = -1;
  for (std::int64_t i = 0; i < n; ++i) {
    lo = std::min(lo, index[i]);
    hi = std::max(hi, index[i]);
  }
  return lo >= 0 && hi < size;
}

void SetPatchPanel(std::int64_t first, std::int64_t count, std::int64_t ow, std::int64_t row,
                   std::int64_t stride, std::int64_t width, PatchPanel* panel) {
  panel->width = width;
  panel->stride = stride;
  panel->pieces.clear();
  for (std::int64_t q = 0; q < count;) {
    const std::int64_t oy = (first + q) / ow;
    const std::int64_t ox = (first + q) % ow;
    const std::int64_t n = std::min({count - q, ow - ox, std::int64_t{16}});
    panel->pieces.push_back({(oy * row + ox) * stride, q, n});
    q += n;
  }
}

namespace {

RML_GCC_CLONES void PackPatchesPortable(const PatchPanel& panel, const float* image,
                                        std::int64_t plane, std::int64_t row, std::int64_t k,
                                        std::int64_t p0, std::int64_t kc, float* out) {
  for (std::int64_t p = p0; p < p0 + kc; ++p) {
    const float* in = image + p / (k * k) * plane + p / k % k * row + p % k;
    float* to = out + (p - p0) * panel.width;
    for (const PatchPanel::Piece& piece : panel.pieces) {
      for (std::int64_t q = 0; q < piece.count; ++q) {
        to[piece.column + q] = in[piece.source + q * panel.stride];
      }
    }
  }
}

#if defined(__x86_64__)
// Strides 1 and 2 with one masked vector per piece, so narrow output rows cost
// no scalar tail. A stride-2 piece takes the even floats of two vectors.
__attribute__((target("avx512f"))) void PackPatchesAvx512(const PatchPanel& panel,
                                                          const float* image, std::int64_t plane,
                                                          std::int64_t row, std::int64_t k,
                                                          std::int64_t p0, std::int64_t kc,
                                                          float* out) {
  struct Move {
    std::int64_t source, column;
    __mmask16 lo, hi, to;
  };
  constexpr std::size_t kMaxPieces = 64;
  Move moves[kMaxPieces];
  const std::size_t pieces = panel.pieces.size();
  for (std::size_t m = 0; m < pieces; ++m) {
    const PatchPanel::Piece& piece = panel.pieces[m];
    const std::int64_t reads = panel.stride * (piece.count - 1) + 1;
    const std::uint64_t in = (std::uint64_t{1} << reads) - 1;
    moves[m] = {piece.source, piece.column, static_cast<__mmask16>(in & 0xffff),
                static_cast<__mmask16>(in >> 16), static_cast<__mmask16>((1u << piece.count) - 1u)};
  }
  const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  std::int64_t c = p0 / (k * k);
  std::int64_t i = p0 / k % k;
  std::int64_t j = p0 % k;
  for (std::int64_t p = 0; p < kc; ++p) {
    const float* in = image + c * plane + i * row + j;
    float* to = out + p * panel.width;
    for (std::size_t m = 0; m < pieces; ++m) {
      const float* from = in + moves[m].source;
      __m512 v = _mm512_maskz_loadu_ps(moves[m].lo, from);
      if (panel.stride == 2) {
        v = _mm512_permutex2var_ps(v, even, _mm512_maskz_loadu_ps(moves[m].hi, from + 16));
      }
      _mm512_mask_storeu_ps(to + moves[m].column, moves[m].to, v);
    }
    if (++j == k) {
      j = 0;
      if (++i == k) {
        i = 0;
        ++c;
      }
    }
  }
}
#endif

}  // namespace

void PackPatches(const PatchPanel& panel, const float* image, std::int64_t plane, std::int64_t row,
                 std::int64_t k, std::int64_t p0, std::int64_t kc, float* out) {
#if defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  // A panel has at most `width` pieces (one-column output rows).
  if (avx512 && panel.stride <= 2 && panel.width <= 64) {
    PackPatchesAvx512(panel, image, plane, row, k, p0, kc, out);
    return;
  }
#endif
  PackPatchesPortable(panel, image, plane, row, k, p0, kc, out);
}

void Pool2dRef(const float* x, std::int64_t planes, std::int64_t h, std::int64_t w, std::int64_t k,
               std::int64_t stride, bool max, float* y) {
  const std::int64_t oh = (h - k) / stride + 1;
  const std::int64_t ow = (w - k) / stride + 1;
  for (std::int64_t p = 0; p < planes; ++p) {
    for (std::int64_t oy = 0; oy < oh; ++oy) {
      for (std::int64_t ox = 0; ox < ow; ++ox) {
        double acc = max ? -INFINITY : 0.0;
        bool nan = false;
        for (std::int64_t i = 0; i < k; ++i) {
          for (std::int64_t j = 0; j < k; ++j) {
            const float v = x[(p * h + oy * stride + i) * w + ox * stride + j];
            nan = nan || std::isnan(v);
            acc = max ? std::max(acc, static_cast<double>(v)) : acc + v;
          }
        }
        y[(p * oh + oy) * ow + ox] =
            nan ? NAN : static_cast<float>(max ? acc : acc / static_cast<double>(k * k));
      }
    }
  }
}

void Pool2dFast(const float* x, std::int64_t planes, std::int64_t h, std::int64_t w, std::int64_t k,
                std::int64_t stride, bool max, float* y, ThreadPool& pool) {
  const std::int64_t oh = (h - k) / stride + 1;
  const std::int64_t ow = (w - k) / stride + 1;
#if defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512 && max && stride <= 2) {
    RowChunked(planes * oh, ow * k * k, pool, [&](std::int64_t r) {
      MaxPoolRowAvx512(x + (r / oh * h + (r % oh) * stride) * w, w, k, stride, ow, y + r * ow);
    });
    return;
  }
#endif
  RowChunked(planes * oh, ow * k * k, pool, [&](std::int64_t r) {
    const std::int64_t p = r / oh;
    PoolRow(x + (p * h + (r % oh) * stride) * w, w, k, stride, ow, max, y + r * ow);
  });
}

void UnaryTile(Unary op, const float* x, float* y, std::int64_t n) { UnaryRun(op, x, y, n); }

void BinaryTile(Binary op, const float* a, bool a_vector, const float* b, bool b_vector, float* y,
                std::int64_t n) {
  switch (op) {
    case Binary::kAdd:
      return BinaryTileImpl<Binary::kAdd>(a, a_vector, b, b_vector, y, n);
    case Binary::kSub:
      return BinaryTileImpl<Binary::kSub>(a, a_vector, b, b_vector, y, n);
    case Binary::kMul:
      return BinaryTileImpl<Binary::kMul>(a, a_vector, b, b_vector, y, n);
    case Binary::kDiv:
      return BinaryTileImpl<Binary::kDiv>(a, a_vector, b, b_vector, y, n);
    case Binary::kMax:
      return BinaryTileImpl<Binary::kMax>(a, a_vector, b, b_vector, y, n);
    case Binary::kMin:
      return BinaryTileImpl<Binary::kMin>(a, a_vector, b, b_vector, y, n);
  }
}

float FastExp(float x) { return ExpApprox(x); }
float FastTanh(float x) { return TanhApprox(x); }
float FastErf(float x) { return ErfApprox(x); }

void UnaryRef(Unary op, const float* x, float* y, std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i) y[i] = static_cast<float>(RefUnary(op, x[i]));
}

void UnaryFast(Unary op, const float* x, float* y, std::int64_t n, ThreadPool& pool) {
  Chunked(n, pool,
          [&](std::int64_t lo, std::int64_t hi) { UnaryRun(op, x + lo, y + lo, hi - lo); });
}

void BinaryRef(Binary op, const float* a, Operand a_layout, const float* b, Operand b_layout,
               float* y, std::int64_t rows, std::int64_t n) {
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t j = 0; j < n; ++j) {
      y[r * n + j] =
          static_cast<float>(RefBinary(op, At(a, a_layout, r, j, n), At(b, b_layout, r, j, n)));
    }
  }
}

void BinaryFast(Binary op, const float* a, Operand a_layout, const float* b, Operand b_layout,
                float* y, std::int64_t rows, std::int64_t n, ThreadPool& pool) {
  const BinaryRowsFn rows_fn = BinaryRowsFor(op);
  const std::int64_t grain = std::max<std::int64_t>(1, kChunk / std::max<std::int64_t>(n, 1));
  pool.ParallelFor(0, rows, grain, [&](std::int64_t begin, std::int64_t end) {
    rows_fn(a, a_layout, b, b_layout, y, begin, end, n);
  });
}

void SoftmaxRef(const float* x, float* y, std::int64_t rows, std::int64_t n, bool log) {
  for (std::int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * n;
    double m = -INFINITY;
    for (std::int64_t j = 0; j < n; ++j) m = std::max(m, static_cast<double>(xr[j]));
    double sum = 0;
    for (std::int64_t j = 0; j < n; ++j) sum += std::exp(xr[j] - m);
    for (std::int64_t j = 0; j < n; ++j) {
      y[r * n + j] =
          static_cast<float>(log ? xr[j] - m - std::log(sum) : std::exp(xr[j] - m) / sum);
    }
  }
}

void SoftmaxFast(const float* x, float* y, std::int64_t rows, std::int64_t n, bool log,
                 ThreadPool& pool) {
  RowChunked(rows, n, pool, [&](std::int64_t r) {
    const float* xr = x + r * n;
    float* yr = y + r * n;
    const float m = RowMax(xr, n);
    const double sum = ExpShiftedSum(xr, m, yr, n);
    if (log) {
      ScaleShift(xr, static_cast<float>(m + std::log(sum)), 1.0f, yr, n);
    } else {
      ScaleShift(yr, 0.0f, static_cast<float>(1.0 / sum), yr, n);
    }
  });
}

void LayerNormRef(const float* x, const float* weight, const float* bias, float* y,
                  std::int64_t rows, std::int64_t n, float eps) {
  for (std::int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * n;
    double mean = 0;
    for (std::int64_t j = 0; j < n; ++j) mean += xr[j];
    mean /= static_cast<double>(n);
    double var = 0;
    for (std::int64_t j = 0; j < n; ++j) var += (xr[j] - mean) * (xr[j] - mean);
    var /= static_cast<double>(n);
    const double inv = 1.0 / std::sqrt(var + eps);
    for (std::int64_t j = 0; j < n; ++j) {
      double v = (xr[j] - mean) * inv;
      if (weight != nullptr) v = v * weight[j] + bias[j];
      y[r * n + j] = static_cast<float>(v);
    }
  }
}

void LayerNormFast(const float* x, const float* weight, const float* bias, float* y,
                   std::int64_t rows, std::int64_t n, float eps, ThreadPool& pool) {
  RowChunked(rows, n, pool, [&](std::int64_t r) {
    const float* xr = x + r * n;
    float* yr = y + r * n;
    const double mean = RowSum(xr, n) / static_cast<double>(n);
    const double var = SquaredDeviationSum(xr, mean, n) / static_cast<double>(n);
    const auto inv = static_cast<float>(1.0 / std::sqrt(var + eps));
    const auto m = static_cast<float>(mean);
    Normalize(xr, m, static_cast<float>(mean - m), inv, weight, bias, yr, n);
  });
}

void ReduceRowsRef(Reduce op, const float* x, float* y, std::int64_t rows, std::int64_t n) {
  for (std::int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * n;
    double acc = op == Reduce::kMax ? -INFINITY : op == Reduce::kMin ? INFINITY : 0.0;
    for (std::int64_t j = 0; j < n; ++j) {
      if (op == Reduce::kMax) {
        acc = std::max(acc, static_cast<double>(xr[j]));
      } else if (op == Reduce::kMin) {
        acc = std::min(acc, static_cast<double>(xr[j]));
      } else {
        acc += xr[j];
      }
    }
    if (op == Reduce::kMean) acc /= static_cast<double>(n);
    y[r] = static_cast<float>(acc);
  }
}

void ReduceRowsFast(Reduce op, const float* x, float* y, std::int64_t rows, std::int64_t n,
                    ThreadPool& pool) {
  RowChunked(rows, n, pool, [&](std::int64_t r) {
    const float* xr = x + r * n;
    switch (op) {
      case Reduce::kSum:
        y[r] = static_cast<float>(RowSum(xr, n));
        break;
      case Reduce::kMean:
        y[r] = static_cast<float>(RowSum(xr, n) / static_cast<double>(n));
        break;
      case Reduce::kMax:
        y[r] = RowMax(xr, n);
        break;
      case Reduce::kMin:
        y[r] = RowMin(xr, n);
        break;
    }
  });
}

}  // namespace rml::graph::kernels

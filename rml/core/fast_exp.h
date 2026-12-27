#ifndef RML_CORE_FAST_EXP_H_
#define RML_CORE_FAST_EXP_H_

// exp in a form that compilers turn into vector code, and a loop over it for
// the widest vectors the CPU has.

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <span>

namespace rml {

// exp by range reduction: x = n ln2 + r with |r| <= ln2 / 2, then a degree-6
// polynomial for e^r (Cephes expf, about 1 ulp) scaled by 2^n built from the
// exponent bits. n is rounded with the 1.5 * 2^23 trick, which vectorizes on
// every x86 level. 2^n is built as 2^(n - 1) * 2 so n = 128 stays in range.
// Inputs below about -86.99, whose exp is near the smallest normal float,
// give 0 (so exp(-inf) is 0) and inputs past the float
// overflow point give +inf.
[[gnu::always_inline]] inline float ExpApprox(float x) {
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

// x[i] = exp(x[i]).
void ExpInPlace(std::span<float> x);

}  // namespace rml

#endif  // RML_CORE_FAST_EXP_H_

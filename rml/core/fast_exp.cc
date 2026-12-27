#include "rml/core/fast_exp.h"

#include <span>

namespace rml {
namespace {

void ExpPortable(std::span<float> x) {
  for (float& v : x) v = ExpApprox(v);
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma"))) void ExpAvx2(std::span<float> x) {
  for (float& v : x) v = ExpApprox(v);
}

__attribute__((target("avx512f,avx512dq,avx512vl"))) void ExpAvx512(std::span<float> x) {
  for (float& v : x) v = ExpApprox(v);
}
#endif

}  // namespace

void ExpInPlace(std::span<float> x) {
#if defined(__x86_64__)
  static const auto best =
      __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") ? &ExpAvx512
      : __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")        ? &ExpAvx2
                                                                               : &ExpPortable;
  best(x);
#else
  ExpPortable(x);
#endif
}

}  // namespace rml

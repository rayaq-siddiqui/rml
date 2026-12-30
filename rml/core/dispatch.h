#ifndef RML_CORE_DISPATCH_H_
#define RML_CORE_DISPATCH_H_

// Turning a run-time dtype into a C++ type, and converting between those
// types. A kernel is written once as a template and called through here:
//
//   DispatchPlain(x.dtype(), [&](auto tag) {
//     using T = decltype(tag);
//     Fill(x.data<T>(), x.numel());
//   });

#include <complex>
#include <cstdint>
#include <type_traits>

#include "rml/core/check.h"
#include "rml/core/dtype.h"

namespace rml::internal {

template <class T>
inline constexpr bool kIsHalf = std::is_same_v<T, Float16> || std::is_same_v<T, BFloat16>;
template <class T>
inline constexpr bool kIsComplex =
    std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>;

// `s` as a D. Float to integer truncates, complex to real drops the imaginary
// part, and anything nonzero becomes true.
template <class D, class S>
D ConvertValue(S s) {
  if constexpr (std::is_same_v<D, S>) {
    return s;
  } else if constexpr (kIsHalf<S>) {
    return ConvertValue<D>(s.ToFloat());
  } else if constexpr (std::is_same_v<D, bool>) {
    return s != S(0);
  } else if constexpr (kIsComplex<S> && kIsComplex<D>) {
    return D(static_cast<typename D::value_type>(s.real()),
             static_cast<typename D::value_type>(s.imag()));
  } else if constexpr (kIsComplex<S>) {
    return ConvertValue<D>(s.real());
  } else if constexpr (kIsComplex<D>) {
    return D(static_cast<typename D::value_type>(s));
  } else if constexpr (kIsHalf<D>) {
    return D::FromFloat(static_cast<float>(s));
  } else {
    return static_cast<D>(s);
  }
}

// Calls fn(T{}) with T the C++ type of a dtype that is not block-quantized.
template <class Fn>
void DispatchPlain(DType dtype, Fn&& fn) {
  switch (dtype) {
    case DType::kF32:
      return fn(float{});
    case DType::kF64:
      return fn(double{});
    case DType::kF16:
      return fn(Float16{});
    case DType::kBF16:
      return fn(BFloat16{});
    case DType::kBool:
      return fn(bool{});
    case DType::kU8:
      return fn(std::uint8_t{});
    case DType::kI8:
      return fn(std::int8_t{});
    case DType::kI16:
      return fn(std::int16_t{});
    case DType::kI32:
      return fn(std::int32_t{});
    case DType::kI64:
      return fn(std::int64_t{});
    case DType::kC64:
      return fn(std::complex<float>{});
    case DType::kC128:
      return fn(std::complex<double>{});
    case DType::kQ8_0:
    case DType::kQ4_0:
      break;
  }
  RML_CHECK(false, "operation does not support quantized dtypes");
}

}  // namespace rml::internal

#endif  // RML_CORE_DISPATCH_H_

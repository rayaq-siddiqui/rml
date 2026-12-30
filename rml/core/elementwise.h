#ifndef RML_CORE_ELEMENTWISE_H_
#define RML_CORE_ELEMENTWISE_H_

// Everything an elementwise op needs besides its formula: dtype dispatch, type
// promotion, broadcasting and strides. An op is one line:
//
//   Tensor Sinh(const Tensor& x) {
//     return internal::Unary<On::kFloat>(x, "Sinh", [](auto v) { return std::sinh(v); });
//   }
//
// The formula is a generic lambda, compiled once per dtype that On allows.

#include <array>
#include <complex>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>

#include "rml/core/check.h"
#include "rml/core/dispatch.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/strided.h"
#include "rml/core/tensor.h"

namespace rml {

// The dtype of a binary op's result, by PyTorch's rules. A rank-0 operand only
// counts when its kind (bool, integer, floating, complex) is the higher one,
// so that adding an f64 scalar to an f32 tensor stays f32.
DType ResultType(const Tensor& a, const Tensor& b);

namespace internal {

// The dtypes a formula is compiled for. Under kFloat and kFloatComplex,
// integers and bools are converted to f32 first, as sqrt(4) must be. Under
// kReal and kNumeric they keep their dtype. f16 and bf16 are computed in f32
// and rounded once.
enum class On { kFloat, kFloatComplex, kReal, kNumeric };

inline constexpr bool KeepsIntegers(On on) { return on == On::kReal || on == On::kNumeric; }
inline constexpr bool TakesComplex(On on) { return on == On::kFloatComplex || on == On::kNumeric; }

// Calls fn(T{}) for the dtypes `on` allows; `dtype` is neither f16 nor bf16.
template <On kOn, class Fn>
void DispatchOn(DType dtype, const char* name, Fn&& fn) {
  DispatchPlain(dtype, [&](auto tag) {
    using T = decltype(tag);
    if constexpr (kIsHalf<T> || (kIsComplex<T> && !TakesComplex(kOn)) ||
                  (std::is_integral_v<T> && !KeepsIntegers(kOn))) {
      RML_CHECK(false, std::string(name) + " does not support " + std::string(DTypeName(dtype)));
    } else {
      fn(tag);
    }
  });
}

inline bool IsHalf(DType dtype) { return dtype == DType::kF16 || dtype == DType::kBF16; }

// The dtype a formula computes in for operands of `dtype`.
template <On kOn>
DType ComputeType(DType dtype) {
  return IsHalf(dtype) || (DTypeIsIntegral(dtype) && !KeepsIntegers(kOn)) ? DType::kF32 : dtype;
}

inline Tensor Cast(const Tensor& x, DType dtype) { return x.dtype() == dtype ? x : x.To(dtype); }

template <class T, class R, class F>
Tensor MapUnary(const Tensor& x, F f) {
  Tensor out = Tensor::Empty(x.shape(), kDTypeOf<R>);
  R* dst = out.data<R>();
  const T* src = x.data<T>();
  ForEachRow<2>(x.shape(), {out.strides(), x.strides()},
                [&](auto offsets, std::int64_t n, auto inner) {
                  R* o = dst + offsets[0];
                  const T* in = src + offsets[1];
                  for (std::int64_t i = 0; i < n; ++i) o[i] = static_cast<R>(f(in[i * inner[1]]));
                });
  return out;
}

// f(x) elementwise. The result has x's dtype (f32 for integers under kFloat),
// or R when it is given: bool for a predicate.
template <On kOn, class R = void, class F>
Tensor Unary(const Tensor& x, const char* name, F f) {
  const DType compute = ComputeType<kOn>(x.dtype());
  const Tensor in = Cast(x, compute);
  Tensor out;
  DispatchOn<kOn>(compute, name, [&](auto tag) {
    using T = decltype(tag);
    out = MapUnary<T, std::conditional_t<std::is_void_v<R>, T, R>>(in, f);
  });
  return std::is_void_v<R> && IsHalf(x.dtype()) ? out.To(x.dtype()) : out;
}

inline Shape BroadcastOrDie(const Tensor& a, const Tensor& b, const char* name) {
  const std::optional<Shape> shape = BroadcastShapes(a.shape(), b.shape());
  RML_CHECK(shape.has_value(), std::string(name) + ": shapes " + a.shape().ToString() + " and " +
                                   b.shape().ToString() + " do not broadcast");
  return *shape;
}

template <class T, class R, class F>
Tensor MapBinary(const Tensor& a, const Tensor& b, const Shape& shape, F f) {
  Tensor out = Tensor::Empty(shape, kDTypeOf<R>);
  const std::array<Strides, 3> strides = {out.strides(),
                                          BroadcastStrides(a.shape(), a.strides(), shape),
                                          BroadcastStrides(b.shape(), b.strides(), shape)};
  R* dst = out.data<R>();
  const T* pa = a.data<T>();
  const T* pb = b.data<T>();
  ForEachRow<3>(shape, strides, [&](auto offsets, std::int64_t n, auto inner) {
    R* o = dst + offsets[0];
    const T* x = pa + offsets[1];
    const T* y = pb + offsets[2];
    for (std::int64_t i = 0; i < n; ++i) {
      o[i] = static_cast<R>(f(x[i * inner[1]], y[i * inner[2]]));
    }
  });
  return out;
}

// f(a, b) elementwise, with both operands converted to ResultType(a, b) and
// broadcast. R works as in Unary.
template <On kOn, class R = void, class F>
Tensor Binary(const Tensor& a, const Tensor& b, const char* name, F f) {
  const Shape shape = BroadcastOrDie(a, b, name);
  const DType result = ResultType(a, b);
  const DType compute = ComputeType<kOn>(result);
  const Tensor x = Cast(a, compute);
  const Tensor y = Cast(b, compute);
  Tensor out;
  DispatchOn<kOn>(compute, name, [&](auto tag) {
    using T = decltype(tag);
    out = MapBinary<T, std::conditional_t<std::is_void_v<R>, T, R>>(x, y, shape, f);
  });
  return std::is_void_v<R> && IsHalf(result) ? out.To(result) : out;
}

// Integer arithmetic wraps around, as in every framework, where C++ leaves
// signed overflow undefined.
template <class T>
T WrapAdd(T x, T y) {
  if constexpr (std::is_integral_v<T>) {
    return static_cast<T>(static_cast<std::uint64_t>(x) + static_cast<std::uint64_t>(y));
  } else {
    return x + y;
  }
}
template <class T>
T WrapSub(T x, T y) {
  if constexpr (std::is_integral_v<T>) {
    return static_cast<T>(static_cast<std::uint64_t>(x) - static_cast<std::uint64_t>(y));
  } else {
    return x - y;
  }
}
template <class T>
T WrapMul(T x, T y) {
  if constexpr (std::is_integral_v<T>) {
    return static_cast<T>(static_cast<std::uint64_t>(x) * static_cast<std::uint64_t>(y));
  } else {
    return x * y;
  }
}

}  // namespace internal
}  // namespace rml

#endif  // RML_CORE_ELEMENTWISE_H_

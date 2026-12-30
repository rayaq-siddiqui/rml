#include "rml/core/ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dispatch.h"
#include "rml/core/dtype.h"
#include "rml/core/elementwise.h"
#include "rml/core/shape.h"
#include "rml/core/strided.h"
#include "rml/core/tensor.h"

namespace rml {

DType ResultType(const Tensor& a, const Tensor& b) {
  const auto kind = [](DType d) {
    return DTypeIsComplex(d) ? 3 : DTypeIsFloating(d) ? 2 : d != DType::kBool ? 1 : 0;
  };
  if (a.rank() == 0 && b.rank() > 0 && kind(a.dtype()) <= kind(b.dtype())) return b.dtype();
  if (b.rank() == 0 && a.rank() > 0 && kind(b.dtype()) <= kind(a.dtype())) return a.dtype();
  return PromoteTypes(a.dtype(), b.dtype());
}

namespace {

using internal::Binary;
using internal::Cast;
using internal::ConvertValue;
using internal::DispatchOn;
using internal::DispatchPlain;
using internal::kIsComplex;
using internal::kIsHalf;
using internal::On;
using internal::Unary;

// Calls reduce(row, n, stride, out_index) for every 1-D run along `axis`,
// where out_index is the flat index of that run in the reduced output.
template <class T, class F>
void ForEachReducedRow(const Tensor& x, int axis, F reduce) {
  // Move the reduced axis last; the remaining axes keep their order, so the
  // rows come out in the row-major order of the output.
  std::array<int, Shape::kMaxRank> order{};
  int k = 0;
  for (int i = 0; i < x.rank(); ++i) {
    if (i != axis) order[static_cast<std::size_t>(k++)] = i;
  }
  order[static_cast<std::size_t>(k)] = axis;
  const Tensor moved =
      x.Permute(std::span<const int>(order.data(), static_cast<std::size_t>(x.rank())));
  const T* src = x.data<T>();
  std::int64_t out_index = 0;
  internal::ForEachRow<1>(moved.shape(), {moved.strides()},
                          [&](auto offsets, std::int64_t n, auto inner) {
                            reduce(src + offsets[0], n, inner[0], out_index++);
                          });
}

Shape ReducedShape(const Tensor& x, int axis, bool keep_dim) {
  Shape s = x.shape();
  if (keep_dim) {
    s[axis] = 1;
  } else {
    s.Erase(axis);
  }
  return s;
}

// f(row, n, stride) over `axis`, in the dtype `kOn` computes in. The result
// type is what f returns.
template <On kOn, class F>
Tensor Reduce(const Tensor& x, int axis, bool keep_dim, const char* name, F f) {
  axis = NormalizeAxis(axis, x.rank());
  RML_CHECK(x.dim(axis) > 0, std::string(name) + ": cannot reduce over an empty axis");
  const DType compute = internal::ComputeType<kOn>(x.dtype());
  const Tensor in = Cast(x, compute);
  Tensor out;
  DispatchOn<kOn>(compute, name, [&](auto tag) {
    using T = decltype(tag);
    using R = decltype(f(static_cast<const T*>(nullptr), std::int64_t{}, std::int64_t{}));
    out = Tensor::Empty(ReducedShape(x, axis, keep_dim), kDTypeOf<R>);
    R* dst = out.data<R>();
    ForEachReducedRow<T>(in, axis,
                         [&](const T* row, std::int64_t n, std::int64_t stride, std::int64_t i) {
                           dst[i] = f(row, n, stride);
                         });
  });
  return out;
}

Tensor RoundLike(const Tensor& result, const Tensor& x) {
  return internal::IsHalf(x.dtype()) ? result.To(x.dtype()) : result;
}

// Rows are summed in a wider type, so long ones do not lose low-order bits.
template <class T>
using SumType = std::conditional_t<std::is_integral_v<T>, std::int64_t,
                                   std::conditional_t<kIsComplex<T>, std::complex<double>, double>>;

constexpr auto kRowSum = [](const auto* row, std::int64_t n, std::int64_t stride) {
  using T = std::remove_cvref_t<decltype(*row)>;
  SumType<T> sum{};
  for (std::int64_t i = 0; i < n; ++i) {
    sum = internal::WrapAdd(sum, static_cast<SumType<T>>(row[i * stride]));
  }
  if constexpr (std::is_integral_v<T>) {
    return sum;
  } else {
    return static_cast<T>(sum);
  }
};

// Like std::max and std::min, but a NaN on either side gives NaN, as in the
// frameworks.
constexpr auto kLarger = [](auto x, auto y) { return x > y || x != x ? x : y; };
constexpr auto kSmaller = [](auto x, auto y) { return x < y || x != x ? x : y; };

template <class Pick>
Tensor Extreme(const Tensor& x, int axis, bool keep_dim, const char* name, Pick pick) {
  return RoundLike(Reduce<On::kReal>(x, axis, keep_dim, name,
                                     [pick](const auto* row, std::int64_t n, std::int64_t stride) {
                                       auto m = row[0];
                                       for (std::int64_t i = 1; i < n; ++i) {
                                         m = pick(m, row[i * stride]);
                                       }
                                       return m;
                                     }),
                   x);
}

void CheckNotBool(const Tensor& x, const char* name) {
  RML_CHECK(x.dtype() != DType::kBool, std::string(name) + " does not support bool");
}

}  // namespace

Tensor Neg(const Tensor& x) {
  CheckNotBool(x, "Neg");
  return Unary<On::kNumeric>(x, "Neg", [](auto v) {
    if constexpr (std::is_integral_v<decltype(v)>)
      return internal::WrapSub(decltype(v){0}, v);
    else
      return -v;
  });
}
Tensor Abs(const Tensor& x) {
  if (x.dtype() == DType::kC64) {
    return internal::MapUnary<std::complex<float>, float>(x, [](auto v) { return std::abs(v); });
  }
  if (x.dtype() == DType::kC128) {
    return internal::MapUnary<std::complex<double>, double>(x, [](auto v) { return std::abs(v); });
  }
  return Unary<On::kReal>(x, "Abs", [](auto v) {
    using T = decltype(v);
    if constexpr (std::is_floating_point_v<T>)
      return std::fabs(v);
    else
      return v < T{0} ? internal::WrapSub(T{0}, v) : v;
  });
}
Tensor Exp(const Tensor& x) {
  return Unary<On::kFloatComplex>(x, "Exp", [](auto v) { return std::exp(v); });
}
Tensor Log(const Tensor& x) {
  return Unary<On::kFloatComplex>(x, "Log", [](auto v) { return std::log(v); });
}
Tensor Sqrt(const Tensor& x) {
  return Unary<On::kFloatComplex>(x, "Sqrt", [](auto v) { return std::sqrt(v); });
}
Tensor Rsqrt(const Tensor& x) {
  return Unary<On::kFloatComplex>(x, "Rsqrt", [](auto v) { return decltype(v)(1) / std::sqrt(v); });
}
Tensor Square(const Tensor& x) {
  CheckNotBool(x, "Square");
  return Unary<On::kNumeric>(x, "Square", [](auto v) { return internal::WrapMul(v, v); });
}
Tensor Tanh(const Tensor& x) {
  return Unary<On::kFloatComplex>(x, "Tanh", [](auto v) { return std::tanh(v); });
}
Tensor Sigmoid(const Tensor& x) {
  return Unary<On::kFloatComplex>(x, "Sigmoid", [](auto v) {
    using T = decltype(v);
    return T(1) / (T(1) + std::exp(-v));
  });
}
Tensor Relu(const Tensor& x) {
  CheckNotBool(x, "Relu");
  return Unary<On::kReal>(x, "Relu", [](auto v) { return v > 0 ? v : decltype(v){0}; });
}
Tensor Silu(const Tensor& x) {
  return Unary<On::kFloat>(x, "Silu", [](auto v) { return v / (decltype(v)(1) + std::exp(-v)); });
}
Tensor Gelu(const Tensor& x) {
  return Unary<On::kFloat>(x, "Gelu", [](auto v) {
    using T = decltype(v);
    constexpr T kSqrt2OverPi = static_cast<T>(0.7978845608028654);
    return T(0.5) * v * (T(1) + std::tanh(kSqrt2OverPi * (v + T(0.044715) * v * v * v)));
  });
}
Tensor Pow(const Tensor& x, double exponent) {
  return Unary<On::kFloatComplex>(
      x, "Pow", [exponent](auto v) { return std::pow(v, ConvertValue<decltype(v)>(exponent)); });
}
Tensor Clamp(const Tensor& x, double lo, double hi) {
  RML_CHECK(lo <= hi, "Clamp needs lo <= hi");
  return Unary<On::kReal>(x, "Clamp", [lo, hi](auto v) {
    using T = decltype(v);
    if constexpr (std::is_floating_point_v<T>) {
      return std::clamp(v, static_cast<T>(lo), static_cast<T>(hi));
    } else {
      const double d = static_cast<double>(v);
      return d < lo ? static_cast<T>(lo) : d > hi ? static_cast<T>(hi) : v;
    }
  });
}
Tensor Sign(const Tensor& x) {
  return Unary<On::kReal>(x, "Sign", [](auto v) {
    using T = decltype(v);
    if (v > T{0}) return T(1);
    if (v < T{0}) return static_cast<T>(-1);
    return v;  // Keeps 0, -0 and NaN.
  });
}

Tensor Add(const Tensor& a, const Tensor& b) {
  return Binary<On::kNumeric>(a, b, "Add", [](auto x, auto y) { return internal::WrapAdd(x, y); });
}
Tensor Sub(const Tensor& a, const Tensor& b) {
  RML_CHECK(a.dtype() != DType::kBool || b.dtype() != DType::kBool,
            "Sub does not support two bool tensors");
  return Binary<On::kNumeric>(a, b, "Sub", [](auto x, auto y) { return internal::WrapSub(x, y); });
}
Tensor Mul(const Tensor& a, const Tensor& b) {
  return Binary<On::kNumeric>(a, b, "Mul", [](auto x, auto y) { return internal::WrapMul(x, y); });
}
Tensor Div(const Tensor& a, const Tensor& b) {
  return Binary<On::kFloatComplex>(a, b, "Div", [](auto x, auto y) { return x / y; });
}
Tensor Maximum(const Tensor& a, const Tensor& b) {
  return Binary<On::kReal>(a, b, "Maximum", kLarger);
}
Tensor Minimum(const Tensor& a, const Tensor& b) {
  return Binary<On::kReal>(a, b, "Minimum", kSmaller);
}
Tensor Greater(const Tensor& a, const Tensor& b) {
  return Binary<On::kReal, bool>(a, b, "Greater", [](auto x, auto y) { return x > y; });
}
Tensor GreaterEqual(const Tensor& a, const Tensor& b) {
  return Binary<On::kReal, bool>(a, b, "GreaterEqual", [](auto x, auto y) { return x >= y; });
}
Tensor Less(const Tensor& a, const Tensor& b) {
  return Binary<On::kReal, bool>(a, b, "Less", [](auto x, auto y) { return x < y; });
}
Tensor LessEqual(const Tensor& a, const Tensor& b) {
  return Binary<On::kReal, bool>(a, b, "LessEqual", [](auto x, auto y) { return x <= y; });
}
Tensor Equal(const Tensor& a, const Tensor& b) {
  return Binary<On::kNumeric, bool>(a, b, "Equal", [](auto x, auto y) { return x == y; });
}

Tensor Where(const Tensor& cond, const Tensor& a, const Tensor& b) {
  std::optional<Shape> shape = BroadcastShapes(a.shape(), b.shape());
  if (shape.has_value()) shape = BroadcastShapes(cond.shape(), *shape);
  RML_CHECK(shape.has_value(), "Where: shapes " + cond.shape().ToString() + ", " +
                                   a.shape().ToString() + " and " + b.shape().ToString() +
                                   " do not broadcast");
  const Tensor mask = Cast(cond, DType::kBool);
  const DType dtype = ResultType(a, b);
  const Tensor x = Cast(a, dtype);
  const Tensor y = Cast(b, dtype);
  Tensor out = Tensor::Empty(*shape, dtype);
  const std::array<Strides, 4> strides = {out.strides(),
                                          BroadcastStrides(mask.shape(), mask.strides(), *shape),
                                          BroadcastStrides(x.shape(), x.strides(), *shape),
                                          BroadcastStrides(y.shape(), y.strides(), *shape)};
  const bool* pc = mask.data<bool>();
  DispatchPlain(dtype, [&](auto tag) {
    using T = decltype(tag);
    T* dst = out.data<T>();
    const T* pa = x.data<T>();
    const T* pb = y.data<T>();
    internal::ForEachRow<4>(*shape, strides, [&](auto offsets, std::int64_t n, auto inner) {
      T* o = dst + offsets[0];
      const bool* c = pc + offsets[1];
      const T* u = pa + offsets[2];
      const T* v = pb + offsets[3];
      for (std::int64_t i = 0; i < n; ++i) {
        o[i] = c[i * inner[1]] ? u[i * inner[2]] : v[i * inner[3]];
      }
    });
  });
  return out;
}

Tensor Add(const Tensor& a, double b) {
  return Unary<On::kFloatComplex>(a, "Add",
                                  [b](auto x) { return x + ConvertValue<decltype(x)>(b); });
}
Tensor Mul(const Tensor& a, double b) {
  return Unary<On::kFloatComplex>(a, "Mul",
                                  [b](auto x) { return x * ConvertValue<decltype(x)>(b); });
}

Tensor Sum(const Tensor& x, int axis, bool keep_dim) {
  axis = NormalizeAxis(axis, x.rank());
  if (x.dim(axis) == 0) {
    return Tensor::Zeros(ReducedShape(x, axis, keep_dim),
                         DTypeIsIntegral(x.dtype()) ? DType::kI64 : x.dtype());
  }
  return RoundLike(Reduce<On::kNumeric>(x, axis, keep_dim, "Sum", kRowSum), x);
}

Tensor Mean(const Tensor& x, int axis, bool keep_dim) {
  return RoundLike(
      Reduce<On::kFloatComplex>(x, axis, keep_dim, "Mean",
                                [](const auto* row, std::int64_t n, std::int64_t stride) {
                                  using T = std::remove_cvref_t<decltype(*row)>;
                                  return kRowSum(row, n, stride) / ConvertValue<T>(n);
                                }),
      x);
}

Tensor Max(const Tensor& x, int axis, bool keep_dim) {
  return Extreme(x, axis, keep_dim, "Max", kLarger);
}

Tensor Min(const Tensor& x, int axis, bool keep_dim) {
  return Extreme(x, axis, keep_dim, "Min", kSmaller);
}

Tensor ArgMax(const Tensor& x, int axis, bool keep_dim) {
  return Reduce<On::kReal>(x, axis, keep_dim, "ArgMax",
                           [](const auto* row, std::int64_t n, std::int64_t stride) {
                             std::int64_t best = 0;
                             for (std::int64_t i = 1; i < n; ++i) {
                               if (row[i * stride] > row[best * stride]) best = i;
                             }
                             return best;
                           });
}

float SumAll(const Tensor& x) {
  const Tensor f = Cast(x, DType::kF32);
  double sum = 0;
  const float* src = f.data<float>();
  internal::ForEachRow<1>(f.shape(), {f.strides()}, [&](auto offsets, std::int64_t n, auto inner) {
    for (std::int64_t i = 0; i < n; ++i) sum += src[offsets[0] + i * inner[0]];
  });
  return static_cast<float>(sum);
}

float MeanAll(const Tensor& x) {
  RML_CHECK(x.numel() > 0, "MeanAll of an empty tensor");
  return SumAll(x) / static_cast<float>(x.numel());
}

float MaxAll(const Tensor& x) {
  RML_CHECK(x.numel() > 0, "MaxAll of an empty tensor");
  const Tensor f = Cast(x, DType::kF32);
  float m = -std::numeric_limits<float>::infinity();
  const float* src = f.data<float>();
  internal::ForEachRow<1>(f.shape(), {f.strides()}, [&](auto offsets, std::int64_t n, auto inner) {
    for (std::int64_t i = 0; i < n; ++i) m = kLarger(m, src[offsets[0] + i * inner[0]]);
  });
  return m;
}

Tensor Softmax(const Tensor& x, int axis) {
  const Tensor shifted = Sub(x, Max(x, axis, /*keep_dim=*/true));
  const Tensor e = Exp(shifted);
  return Div(e, Sum(e, axis, /*keep_dim=*/true));
}

Tensor LogSoftmax(const Tensor& x, int axis) {
  const Tensor shifted = Sub(x, Max(x, axis, /*keep_dim=*/true));
  return Sub(shifted, Log(Sum(Exp(shifted), axis, /*keep_dim=*/true)));
}

namespace {

struct IndexLayout {
  std::int64_t outer;
  std::int64_t axis_dim;
  std::int64_t inner;
  Shape gathered;
};

IndexLayout CheckIndex(const Tensor& x, int& axis, const Tensor& index, const char* name) {
  RML_CHECK(index.dtype() == DType::kI32 || index.dtype() == DType::kI64,
            std::string(name) + " needs an i32 or i64 index, got " +
                std::string(DTypeName(index.dtype())));
  axis = NormalizeAxis(axis, x.rank());
  IndexLayout layout{1, x.dim(axis), 1, Shape{}};
  for (int i = 0; i < axis; ++i) layout.outer *= x.dim(i);
  for (int i = axis + 1; i < x.rank(); ++i) layout.inner *= x.dim(i);
  std::vector<std::int64_t> dims(x.shape().dims().begin(), x.shape().dims().begin() + axis);
  dims.insert(dims.end(), index.shape().dims().begin(), index.shape().dims().end());
  dims.insert(dims.end(), x.shape().dims().begin() + axis + 1, x.shape().dims().end());
  layout.gathered = Shape(std::span<const std::int64_t>(dims));
  return layout;
}

// The index as contiguous i64, checked against the size of the axis.
Tensor CheckedIndex(const Tensor& index, std::int64_t n, const char* name) {
  Tensor out = Cast(index, DType::kI64).Contiguous();
  const std::int64_t* idx = out.data<std::int64_t>();
  for (std::int64_t j = 0; j < out.numel(); ++j) {
    RML_CHECK(idx[j] >= 0 && idx[j] < n, std::string(name) + ": index " + std::to_string(idx[j]) +
                                             " out of range for dimension " + std::to_string(n));
  }
  return out;
}

}  // namespace

Tensor IndexSelect(const Tensor& x, int axis, const Tensor& index) {
  const IndexLayout l = CheckIndex(x, axis, index, "IndexSelect");
  const Tensor xc = x.Contiguous();
  const Tensor ic = CheckedIndex(index, l.axis_dim, "IndexSelect");
  const std::int64_t* idx = ic.data<std::int64_t>();
  const std::int64_t k = ic.numel();
  Tensor out = Tensor::Empty(l.gathered, x.dtype());
  DispatchPlain(x.dtype(), [&](auto tag) {
    using T = decltype(tag);
    const T* src = xc.data<T>();
    T* dst = out.data<T>();
    for (std::int64_t o = 0; o < l.outer; ++o) {
      for (std::int64_t j = 0; j < k; ++j) {
        std::copy_n(src + (o * l.axis_dim + idx[j]) * l.inner, l.inner,
                    dst + (o * k + j) * l.inner);
      }
    }
  });
  return out;
}

Tensor IndexAdd(const Tensor& x, int axis, const Tensor& index, const Tensor& source) {
  const IndexLayout l = CheckIndex(x, axis, index, "IndexAdd");
  RML_CHECK(source.dtype() == x.dtype(), "IndexAdd: source and target need the same dtype");
  RML_CHECK(source.shape() == l.gathered, "IndexAdd: source shape " + source.shape().ToString() +
                                              " should be " + l.gathered.ToString());
  Tensor out = x.Clone();
  const Tensor sc = source.Contiguous();
  const Tensor ic = CheckedIndex(index, l.axis_dim, "IndexAdd");
  const std::int64_t* idx = ic.data<std::int64_t>();
  const std::int64_t k = ic.numel();
  DispatchOn<On::kNumeric>(x.dtype(), "IndexAdd", [&](auto tag) {
    using T = decltype(tag);
    const T* src = sc.data<T>();
    T* dst = out.data<T>();
    for (std::int64_t o = 0; o < l.outer; ++o) {
      for (std::int64_t j = 0; j < k; ++j) {
        T* d = dst + (o * l.axis_dim + idx[j]) * l.inner;
        const T* s = src + (o * k + j) * l.inner;
        for (std::int64_t i = 0; i < l.inner; ++i) d[i] = internal::WrapAdd(d[i], s[i]);
      }
    }
  });
  return out;
}

Tensor Concat(std::span<const Tensor> parts, int axis) {
  RML_CHECK(!parts.empty(), "Concat: needs at least one tensor");
  const Tensor& first = parts.front();
  axis = NormalizeAxis(axis, first.rank());
  Shape shape = first.shape();
  shape[axis] = 0;
  for (const Tensor& part : parts) {
    bool fits = part.dtype() == first.dtype() && part.rank() == first.rank();
    for (int d = 0; fits && d < first.rank(); ++d) fits = d == axis || part.dim(d) == first.dim(d);
    RML_CHECK(fits, "Concat: cannot join " + part.shape().ToString() + " to " +
                        first.shape().ToString() + " along axis " + std::to_string(axis));
    shape[axis] += part.dim(axis);
  }
  Tensor out = Tensor::Empty(shape, first.dtype());
  std::int64_t offset = 0;
  for (const Tensor& part : parts) {
    out.Slice(axis, offset, offset + part.dim(axis)).CopyFrom(part);
    offset += part.dim(axis);
  }
  return out;
}

bool AllClose(const Tensor& a, const Tensor& b, float rtol, float atol) {
  if (a.shape() != b.shape()) return false;
  const bool complex = DTypeIsComplex(a.dtype()) || DTypeIsComplex(b.dtype());
  const DType wide = complex ? DType::kC128 : DType::kF64;
  const Tensor x = Cast(a, wide);
  const Tensor y = Cast(b, wide);
  bool close = true;
  DispatchOn<On::kFloatComplex>(wide, "AllClose", [&](auto tag) {
    using T = decltype(tag);
    const T* px = x.data<T>();
    const T* py = y.data<T>();
    const double r = rtol;
    const double t = atol;
    internal::ForEachRow<2>(x.shape(), {x.strides(), y.strides()},
                            [&](auto offsets, std::int64_t n, auto inner) {
                              for (std::int64_t i = 0; i < n; ++i) {
                                const T u = px[offsets[0] + i * inner[0]];
                                const T v = py[offsets[1] + i * inner[1]];
                                // Written so that NaN on either side compares false.
                                if (!(std::abs(u - v) <= t + r * std::abs(v)) && u != v) {
                                  close = false;
                                }
                              }
                            });
  });
  return close;
}

}  // namespace rml

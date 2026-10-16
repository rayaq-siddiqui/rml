#include "rml/core/ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/strided.h"
#include "rml/core/tensor.h"

namespace rml {
namespace {

void CheckF32(const Tensor& x, const char* op) {
  RML_CHECK(x.dtype() == DType::kF32,
            std::string(op) + " needs an f32 tensor, got " + std::string(DTypeName(x.dtype())));
}

template <class F>
Tensor Unary(const Tensor& x, const char* name, F f) {
  CheckF32(x, name);
  Tensor out = Tensor::Empty(x.shape());
  float* dst = out.data<float>();
  const float* src = x.data<float>();
  internal::ForEachRow<2>(x.shape(), {out.strides(), x.strides()},
                          [&](auto offsets, std::int64_t n, auto inner) {
                            float* o = dst + offsets[0];
                            const float* in = src + offsets[1];
                            for (std::int64_t i = 0; i < n; ++i) o[i] = f(in[i * inner[1]]);
                          });
  return out;
}

template <class F>
Tensor Binary(const Tensor& a, const Tensor& b, const char* name, F f) {
  CheckF32(a, name);
  CheckF32(b, name);
  const std::optional<Shape> shape = BroadcastShapes(a.shape(), b.shape());
  RML_CHECK(shape.has_value(), std::string(name) + ": shapes " + a.shape().ToString() + " and " +
                                   b.shape().ToString() + " do not broadcast");
  Tensor out = Tensor::Empty(*shape);
  const std::array<Strides, 3> strides = {out.strides(),
                                          BroadcastStrides(a.shape(), a.strides(), *shape),
                                          BroadcastStrides(b.shape(), b.strides(), *shape)};
  float* dst = out.data<float>();
  const float* pa = a.data<float>();
  const float* pb = b.data<float>();
  internal::ForEachRow<3>(*shape, strides, [&](auto offsets, std::int64_t n, auto inner) {
    float* o = dst + offsets[0];
    const float* x = pa + offsets[1];
    const float* y = pb + offsets[2];
    for (std::int64_t i = 0; i < n; ++i) o[i] = f(x[i * inner[1]], y[i * inner[2]]);
  });
  return out;
}

// Calls reduce(row, n, stride, out_index) for every 1-D run along `axis`,
// where out_index is the flat index of that run in the reduced output.
template <class F>
void ForEachReducedRow(const Tensor& x, int axis, F reduce) {
  RML_CHECK(x.dim(axis) > 0, "cannot reduce over an empty axis");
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
  const float* src = x.data<float>();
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

template <class T, class F>
Tensor Reduce(const Tensor& x, int axis, bool keep_dim, const char* name, F f) {
  CheckF32(x, name);
  axis = NormalizeAxis(axis, x.rank());
  Tensor out = Tensor::Empty(ReducedShape(x, axis, keep_dim), kDTypeOf<T>);
  T* dst = out.data<T>();
  ForEachReducedRow(x, axis,
                    [&](const float* row, std::int64_t n, std::int64_t stride, std::int64_t i) {
                      dst[i] = f(row, n, stride);
                    });
  return out;
}

float RowSum(const float* row, std::int64_t n, std::int64_t stride) {
  // Accumulate in double so long rows do not lose low-order bits.
  double sum = 0;
  for (std::int64_t i = 0; i < n; ++i) sum += row[i * stride];
  return static_cast<float>(sum);
}

float RowMax(const float* row, std::int64_t n, std::int64_t stride) {
  float m = row[0];
  for (std::int64_t i = 1; i < n; ++i) m = std::max(m, row[i * stride]);
  return m;
}

}  // namespace

Tensor Neg(const Tensor& x) {
  return Unary(x, "Neg", [](float v) { return -v; });
}
Tensor Abs(const Tensor& x) {
  return Unary(x, "Abs", [](float v) { return std::fabs(v); });
}
Tensor Exp(const Tensor& x) {
  return Unary(x, "Exp", [](float v) { return std::exp(v); });
}
Tensor Log(const Tensor& x) {
  return Unary(x, "Log", [](float v) { return std::log(v); });
}
Tensor Sqrt(const Tensor& x) {
  return Unary(x, "Sqrt", [](float v) { return std::sqrt(v); });
}
Tensor Rsqrt(const Tensor& x) {
  return Unary(x, "Rsqrt", [](float v) { return 1.0f / std::sqrt(v); });
}
Tensor Square(const Tensor& x) {
  return Unary(x, "Square", [](float v) { return v * v; });
}
Tensor Tanh(const Tensor& x) {
  return Unary(x, "Tanh", [](float v) { return std::tanh(v); });
}
Tensor Sigmoid(const Tensor& x) {
  return Unary(x, "Sigmoid", [](float v) { return 1.0f / (1.0f + std::exp(-v)); });
}
Tensor Relu(const Tensor& x) {
  return Unary(x, "Relu", [](float v) { return v > 0 ? v : 0.0f; });
}
Tensor Silu(const Tensor& x) {
  return Unary(x, "Silu", [](float v) { return v / (1.0f + std::exp(-v)); });
}
Tensor Gelu(const Tensor& x) {
  return Unary(x, "Gelu", [](float v) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
  });
}
Tensor Pow(const Tensor& x, float exponent) {
  return Unary(x, "Pow", [exponent](float v) { return std::pow(v, exponent); });
}
Tensor Clamp(const Tensor& x, float lo, float hi) {
  RML_CHECK(lo <= hi, "Clamp needs lo <= hi");
  return Unary(x, "Clamp", [lo, hi](float v) { return std::clamp(v, lo, hi); });
}
Tensor Sign(const Tensor& x) {
  return Unary(x, "Sign", [](float v) {
    if (v > 0) return 1.0f;
    if (v < 0) return -1.0f;
    return v;  // Keeps 0, -0 and NaN.
  });
}

Tensor Add(const Tensor& a, const Tensor& b) {
  return Binary(a, b, "Add", [](float x, float y) { return x + y; });
}
Tensor Sub(const Tensor& a, const Tensor& b) {
  return Binary(a, b, "Sub", [](float x, float y) { return x - y; });
}
Tensor Mul(const Tensor& a, const Tensor& b) {
  return Binary(a, b, "Mul", [](float x, float y) { return x * y; });
}
Tensor Div(const Tensor& a, const Tensor& b) {
  return Binary(a, b, "Div", [](float x, float y) { return x / y; });
}
Tensor Maximum(const Tensor& a, const Tensor& b) {
  return Binary(a, b, "Maximum", [](float x, float y) { return std::max(x, y); });
}
Tensor Minimum(const Tensor& a, const Tensor& b) {
  return Binary(a, b, "Minimum", [](float x, float y) { return std::min(x, y); });
}
Tensor Greater(const Tensor& a, const Tensor& b) {
  return Binary(a, b, "Greater", [](float x, float y) { return x > y ? 1.0f : 0.0f; });
}
Tensor GreaterEqual(const Tensor& a, const Tensor& b) {
  return Binary(a, b, "GreaterEqual", [](float x, float y) { return x >= y ? 1.0f : 0.0f; });
}
Tensor Less(const Tensor& a, const Tensor& b) {
  return Binary(a, b, "Less", [](float x, float y) { return x < y ? 1.0f : 0.0f; });
}
Tensor LessEqual(const Tensor& a, const Tensor& b) {
  return Binary(a, b, "LessEqual", [](float x, float y) { return x <= y ? 1.0f : 0.0f; });
}
Tensor Equal(const Tensor& a, const Tensor& b) {
  return Binary(a, b, "Equal", [](float x, float y) { return x == y ? 1.0f : 0.0f; });
}

Tensor Where(const Tensor& cond, const Tensor& a, const Tensor& b) {
  CheckF32(cond, "Where");
  CheckF32(a, "Where");
  CheckF32(b, "Where");
  std::optional<Shape> shape = BroadcastShapes(a.shape(), b.shape());
  if (shape.has_value()) shape = BroadcastShapes(cond.shape(), *shape);
  RML_CHECK(shape.has_value(), "Where: shapes " + cond.shape().ToString() + ", " +
                                   a.shape().ToString() + " and " + b.shape().ToString() +
                                   " do not broadcast");
  Tensor out = Tensor::Empty(*shape);
  const std::array<Strides, 4> strides = {out.strides(),
                                          BroadcastStrides(cond.shape(), cond.strides(), *shape),
                                          BroadcastStrides(a.shape(), a.strides(), *shape),
                                          BroadcastStrides(b.shape(), b.strides(), *shape)};
  float* dst = out.data<float>();
  const float* pc = cond.data<float>();
  const float* pa = a.data<float>();
  const float* pb = b.data<float>();
  internal::ForEachRow<4>(*shape, strides, [&](auto offsets, std::int64_t n, auto inner) {
    float* o = dst + offsets[0];
    const float* c = pc + offsets[1];
    const float* x = pa + offsets[2];
    const float* y = pb + offsets[3];
    for (std::int64_t i = 0; i < n; ++i) {
      o[i] = c[i * inner[1]] != 0.0f ? x[i * inner[2]] : y[i * inner[3]];
    }
  });
  return out;
}

Tensor Add(const Tensor& a, float b) {
  return Unary(a, "Add", [b](float x) { return x + b; });
}
Tensor Mul(const Tensor& a, float b) {
  return Unary(a, "Mul", [b](float x) { return x * b; });
}

Tensor Sum(const Tensor& x, int axis, bool keep_dim) {
  return Reduce<float>(x, axis, keep_dim, "Sum", RowSum);
}

Tensor Mean(const Tensor& x, int axis, bool keep_dim) {
  return Reduce<float>(x, axis, keep_dim, "Mean",
                       [](const float* row, std::int64_t n, std::int64_t stride) {
                         return RowSum(row, n, stride) / static_cast<float>(n);
                       });
}

Tensor Max(const Tensor& x, int axis, bool keep_dim) {
  return Reduce<float>(x, axis, keep_dim, "Max", RowMax);
}

Tensor Min(const Tensor& x, int axis, bool keep_dim) {
  return Reduce<float>(x, axis, keep_dim, "Min",
                       [](const float* row, std::int64_t n, std::int64_t stride) {
                         float m = row[0];
                         for (std::int64_t i = 1; i < n; ++i) m = std::min(m, row[i * stride]);
                         return m;
                       });
}

Tensor ArgMax(const Tensor& x, int axis, bool keep_dim) {
  return Reduce<std::int32_t>(x, axis, keep_dim, "ArgMax",
                              [](const float* row, std::int64_t n, std::int64_t stride) {
                                std::int64_t best = 0;
                                for (std::int64_t i = 1; i < n; ++i) {
                                  if (row[i * stride] > row[best * stride]) best = i;
                                }
                                return static_cast<std::int32_t>(best);
                              });
}

float SumAll(const Tensor& x) {
  CheckF32(x, "SumAll");
  double sum = 0;
  const float* src = x.data<float>();
  internal::ForEachRow<1>(x.shape(), {x.strides()}, [&](auto offsets, std::int64_t n, auto inner) {
    for (std::int64_t i = 0; i < n; ++i) sum += src[offsets[0] + i * inner[0]];
  });
  return static_cast<float>(sum);
}

float MeanAll(const Tensor& x) {
  RML_CHECK(x.numel() > 0, "MeanAll of an empty tensor");
  return SumAll(x) / static_cast<float>(x.numel());
}

float MaxAll(const Tensor& x) {
  CheckF32(x, "MaxAll");
  RML_CHECK(x.numel() > 0, "MaxAll of an empty tensor");
  float m = -std::numeric_limits<float>::infinity();
  const float* src = x.data<float>();
  internal::ForEachRow<1>(x.shape(), {x.strides()}, [&](auto offsets, std::int64_t n, auto inner) {
    for (std::int64_t i = 0; i < n; ++i) m = std::max(m, src[offsets[0] + i * inner[0]]);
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
  CheckF32(x, name);
  RML_CHECK(index.dtype() == DType::kI32, std::string(name) + " needs an i32 index, got " +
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

std::int64_t CheckedIndex(std::int32_t i, std::int64_t n, const char* name) {
  RML_CHECK(i >= 0 && i < n, std::string(name) + ": index " + std::to_string(i) +
                                 " out of range for dimension " + std::to_string(n));
  return i;
}

}  // namespace

Tensor IndexSelect(const Tensor& x, int axis, const Tensor& index) {
  const IndexLayout l = CheckIndex(x, axis, index, "IndexSelect");
  const Tensor xc = x.Contiguous();
  const Tensor ic = index.Contiguous();
  const float* src = xc.data<float>();
  const std::int32_t* idx = ic.data<std::int32_t>();
  const std::int64_t k = ic.numel();
  Tensor out = Tensor::Empty(l.gathered);
  float* dst = out.data<float>();
  for (std::int64_t o = 0; o < l.outer; ++o) {
    for (std::int64_t j = 0; j < k; ++j) {
      const std::int64_t row = CheckedIndex(idx[j], l.axis_dim, "IndexSelect");
      std::copy_n(src + (o * l.axis_dim + row) * l.inner, l.inner, dst + (o * k + j) * l.inner);
    }
  }
  return out;
}

Tensor IndexAdd(const Tensor& x, int axis, const Tensor& index, const Tensor& source) {
  const IndexLayout l = CheckIndex(x, axis, index, "IndexAdd");
  CheckF32(source, "IndexAdd");
  RML_CHECK(source.shape() == l.gathered, "IndexAdd: source shape " + source.shape().ToString() +
                                              " should be " + l.gathered.ToString());
  Tensor out = x.Clone();
  const Tensor sc = source.Contiguous();
  const Tensor ic = index.Contiguous();
  const float* src = sc.data<float>();
  const std::int32_t* idx = ic.data<std::int32_t>();
  const std::int64_t k = ic.numel();
  float* dst = out.data<float>();
  for (std::int64_t o = 0; o < l.outer; ++o) {
    for (std::int64_t j = 0; j < k; ++j) {
      const std::int64_t row = CheckedIndex(idx[j], l.axis_dim, "IndexAdd");
      float* d = dst + (o * l.axis_dim + row) * l.inner;
      const float* s = src + (o * k + j) * l.inner;
      for (std::int64_t i = 0; i < l.inner; ++i) d[i] += s[i];
    }
  }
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
  CheckF32(a, "AllClose");
  CheckF32(b, "AllClose");
  if (a.shape() != b.shape()) return false;
  bool close = true;
  const float* pa = a.data<float>();
  const float* pb = b.data<float>();
  internal::ForEachRow<2>(a.shape(), {a.strides(), b.strides()},
                          [&](auto offsets, std::int64_t n, auto inner) {
                            for (std::int64_t i = 0; i < n; ++i) {
                              const float x = pa[offsets[0] + i * inner[0]];
                              const float y = pb[offsets[1] + i * inner[1]];
                              // Written so that NaN on either side compares false.
                              if (!(std::fabs(x - y) <= atol + rtol * std::fabs(y)) && x != y) {
                                close = false;
                              }
                            }
                          });
  return close;
}

}  // namespace rml

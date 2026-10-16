#include "rml/autograd/ops.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matmul.h"

namespace rml::autograd {

namespace internal {

Tensor SumTo(const Tensor& grad, const Shape& shape) {
  if (grad.shape() == shape) return grad;
  RML_CHECK(grad.rank() >= shape.rank(), "SumTo: cannot sum " + grad.shape().ToString() +
                                             " to the larger rank of " + shape.ToString());
  Tensor g = grad;
  while (g.rank() > shape.rank()) g = rml::Sum(g, 0);
  for (int axis = 0; axis < shape.rank(); ++axis) {
    if (shape[axis] == 1 && g.dim(axis) != 1) g = rml::Sum(g, axis, /*keep_dim=*/true);
  }
  RML_CHECK(g.shape() == shape,
            "SumTo: " + grad.shape().ToString() + " is not a broadcast of " + shape.ToString());
  return g;
}

}  // namespace internal

namespace {

using internal::SumTo;

Variable Record(Tensor value, const char* name, std::initializer_list<Variable> inputs,
                BackwardFn backward) {
  return MakeResult(std::move(value), name,
                    std::span<const Variable>(inputs.begin(), inputs.size()), std::move(backward));
}

// For ops whose gradient is g times a local derivative of the input alone.
template <class Derivative>
Variable UnaryOp(const Variable& x, Tensor value, const char* name, Derivative derivative) {
  return Record(std::move(value), name, {x},
                [derivative = std::move(derivative)](const Tensor& g, std::span<const bool>) {
                  return std::vector<Tensor>{rml::Mul(g, derivative())};
                });
}

Tensor Scalar(float v) { return Tensor::Scalar(v); }

}  // namespace

// --- Elementwise, broadcasting ---

Variable Add(const Variable& a, const Variable& b) {
  return Record(rml::Add(a.value(), b.value()), "Add", {a, b},
                [sa = a.shape(), sb = b.shape()](const Tensor& g, std::span<const bool> needs) {
                  return std::vector<Tensor>{needs[0] ? SumTo(g, sa) : Tensor(),
                                             needs[1] ? SumTo(g, sb) : Tensor()};
                });
}

Variable Sub(const Variable& a, const Variable& b) {
  return Record(rml::Sub(a.value(), b.value()), "Sub", {a, b},
                [sa = a.shape(), sb = b.shape()](const Tensor& g, std::span<const bool> needs) {
                  return std::vector<Tensor>{needs[0] ? SumTo(g, sa) : Tensor(),
                                             needs[1] ? SumTo(rml::Neg(g), sb) : Tensor()};
                });
}

Variable Mul(const Variable& a, const Variable& b) {
  return Record(rml::Mul(a.value(), b.value()), "Mul", {a, b},
                [va = a.value(), vb = b.value()](const Tensor& g, std::span<const bool> needs) {
                  return std::vector<Tensor>{
                      needs[0] ? SumTo(rml::Mul(g, vb), va.shape()) : Tensor(),
                      needs[1] ? SumTo(rml::Mul(g, va), vb.shape()) : Tensor()};
                });
}

Variable Div(const Variable& a, const Variable& b) {
  return Record(rml::Div(a.value(), b.value()), "Div", {a, b},
                [va = a.value(), vb = b.value()](const Tensor& g, std::span<const bool> needs) {
                  Tensor ga, gb;
                  if (needs[0]) ga = SumTo(rml::Div(g, vb), va.shape());
                  if (needs[1]) {
                    const Tensor q = rml::Div(rml::Mul(g, va), rml::Square(vb));
                    gb = SumTo(rml::Neg(q), vb.shape());
                  }
                  return std::vector<Tensor>{ga, gb};
                });
}

Variable Maximum(const Variable& a, const Variable& b) {
  return Record(
      rml::Maximum(a.value(), b.value()), "Maximum", {a, b},
      [va = a.value(), vb = b.value()](const Tensor& g, std::span<const bool> needs) {
        const Tensor to_a = rml::GreaterEqual(va, vb);
        return std::vector<Tensor>{
            needs[0] ? SumTo(rml::Mul(g, to_a), va.shape()) : Tensor(),
            needs[1] ? SumTo(rml::Mul(g, rml::Sub(Scalar(1), to_a)), vb.shape()) : Tensor()};
      });
}

Variable Minimum(const Variable& a, const Variable& b) {
  return Record(
      rml::Minimum(a.value(), b.value()), "Minimum", {a, b},
      [va = a.value(), vb = b.value()](const Tensor& g, std::span<const bool> needs) {
        const Tensor to_a = rml::LessEqual(va, vb);
        return std::vector<Tensor>{
            needs[0] ? SumTo(rml::Mul(g, to_a), va.shape()) : Tensor(),
            needs[1] ? SumTo(rml::Mul(g, rml::Sub(Scalar(1), to_a)), vb.shape()) : Tensor()};
      });
}

Variable Add(const Variable& a, float b) {
  return Record(rml::Add(a.value(), b), "Add", {a},
                [](const Tensor& g, std::span<const bool>) { return std::vector<Tensor>{g}; });
}

Variable Mul(const Variable& a, float b) {
  return Record(rml::Mul(a.value(), b), "Mul", {a}, [b](const Tensor& g, std::span<const bool>) {
    return std::vector<Tensor>{rml::Mul(g, b)};
  });
}

// --- Elementwise, unary ---

Variable Neg(const Variable& x) {
  return Record(rml::Neg(x.value()), "Neg", {x}, [](const Tensor& g, std::span<const bool>) {
    return std::vector<Tensor>{rml::Neg(g)};
  });
}

Variable Exp(const Variable& x) {
  Tensor y = rml::Exp(x.value());
  return UnaryOp(x, y, "Exp", [y] { return y; });
}

Variable Log(const Variable& x) {
  return Record(rml::Log(x.value()), "Log", {x}, [vx = x.value()](const Tensor& g, auto) {
    return std::vector<Tensor>{rml::Div(g, vx)};
  });
}

Variable Sqrt(const Variable& x) {
  Tensor y = rml::Sqrt(x.value());
  return Record(y, "Sqrt", {x}, [y](const Tensor& g, std::span<const bool>) {
    return std::vector<Tensor>{rml::Div(rml::Mul(g, 0.5f), y)};
  });
}

Variable Square(const Variable& x) {
  return UnaryOp(x, rml::Square(x.value()), "Square",
                 [vx = x.value()] { return rml::Mul(vx, 2.0f); });
}

Variable Pow(const Variable& x, float exponent) {
  return UnaryOp(x, rml::Pow(x.value(), exponent), "Pow", [vx = x.value(), exponent] {
    return rml::Mul(rml::Pow(vx, exponent - 1.0f), exponent);
  });
}

Variable Abs(const Variable& x) {
  return UnaryOp(x, rml::Abs(x.value()), "Abs", [vx = x.value()] { return rml::Sign(vx); });
}

Variable Tanh(const Variable& x) {
  Tensor y = rml::Tanh(x.value());
  return UnaryOp(x, y, "Tanh", [y] { return rml::Sub(Scalar(1), rml::Square(y)); });
}

Variable Sigmoid(const Variable& x) {
  Tensor y = rml::Sigmoid(x.value());
  return UnaryOp(x, y, "Sigmoid", [y] { return rml::Mul(y, rml::Sub(Scalar(1), y)); });
}

Variable Relu(const Variable& x) {
  return UnaryOp(x, rml::Relu(x.value()), "Relu",
                 [vx = x.value()] { return rml::Greater(vx, Scalar(0)); });
}

Variable Silu(const Variable& x) {
  return UnaryOp(x, rml::Silu(x.value()), "Silu", [vx = x.value()] {
    const Tensor s = rml::Sigmoid(vx);
    return rml::Mul(s, rml::Add(rml::Mul(vx, rml::Sub(Scalar(1), s)), 1.0f));
  });
}

// y = x/2 (1 + tanh(u)) with u = c (x + k x^3), so
// dy/dx = (1 + tanh(u)) / 2 + x/2 (1 - tanh(u)^2) c (1 + 3 k x^2).
Variable Gelu(const Variable& x) {
  return UnaryOp(x, rml::Gelu(x.value()), "Gelu", [vx = x.value()] {
    const float c = std::sqrt(2.0f / std::numbers::pi_v<float>);
    constexpr float kCubic = 0.044715f;
    const Tensor x2 = rml::Square(vx);
    const Tensor u = rml::Mul(rml::Mul(vx, rml::Add(rml::Mul(x2, kCubic), 1.0f)), c);
    const Tensor t = rml::Tanh(u);
    const Tensor du = rml::Mul(rml::Add(rml::Mul(x2, 3.0f * kCubic), 1.0f), c);
    const Tensor left = rml::Mul(rml::Add(t, 1.0f), 0.5f);
    const Tensor right =
        rml::Mul(rml::Mul(rml::Mul(vx, 0.5f), rml::Sub(Scalar(1), rml::Square(t))), du);
    return rml::Add(left, right);
  });
}

Variable Clamp(const Variable& x, float lo, float hi) {
  return UnaryOp(x, rml::Clamp(x.value(), lo, hi), "Clamp", [vx = x.value(), lo, hi] {
    return rml::Mul(rml::GreaterEqual(vx, Scalar(lo)), rml::LessEqual(vx, Scalar(hi)));
  });
}

// --- Reductions ---

namespace {

// Spreads the gradient of a reduction over `axis` back over the axis.
Tensor Unreduce(const Tensor& g, const Shape& shape, int axis, bool keep_dim) {
  const Tensor kept = keep_dim ? g : g.Unsqueeze(axis);
  return kept.Expand(shape);
}

}  // namespace

Variable Sum(const Variable& x, int axis, bool keep_dim) {
  axis = NormalizeAxis(axis, x.rank());
  return Record(rml::Sum(x.value(), axis, keep_dim), "Sum", {x},
                [shape = x.shape(), axis, keep_dim](const Tensor& g, std::span<const bool>) {
                  return std::vector<Tensor>{Unreduce(g, shape, axis, keep_dim)};
                });
}

Variable Mean(const Variable& x, int axis, bool keep_dim) {
  axis = NormalizeAxis(axis, x.rank());
  return Record(
      rml::Mean(x.value(), axis, keep_dim), "Mean", {x},
      [shape = x.shape(), axis, keep_dim](const Tensor& g, std::span<const bool>) {
        const float n = static_cast<float>(shape[axis]);
        return std::vector<Tensor>{Unreduce(rml::Mul(g, 1.0f / n), shape, axis, keep_dim)};
      });
}

Variable SumAll(const Variable& x) {
  return Record(Tensor::Scalar(rml::SumAll(x.value())), "SumAll", {x},
                [shape = x.shape()](const Tensor& g, std::span<const bool>) {
                  return std::vector<Tensor>{g.Expand(shape)};
                });
}

Variable MeanAll(const Variable& x) {
  return Record(Tensor::Scalar(rml::MeanAll(x.value())), "MeanAll", {x},
                [shape = x.shape()](const Tensor& g, std::span<const bool>) {
                  const float n = static_cast<float>(shape.NumElements());
                  return std::vector<Tensor>{rml::Mul(g, 1.0f / n).Expand(shape)};
                });
}

// --- Along an axis ---

Variable Softmax(const Variable& x, int axis) {
  axis = NormalizeAxis(axis, x.rank());
  Tensor y = rml::Softmax(x.value(), axis);
  return Record(y, "Softmax", {x}, [y, axis](const Tensor& g, std::span<const bool>) {
    const Tensor dot = rml::Sum(rml::Mul(g, y), axis, /*keep_dim=*/true);
    return std::vector<Tensor>{rml::Mul(y, rml::Sub(g, dot))};
  });
}

Variable LogSoftmax(const Variable& x, int axis) {
  axis = NormalizeAxis(axis, x.rank());
  Tensor y = rml::LogSoftmax(x.value(), axis);
  return Record(y, "LogSoftmax", {x}, [y, axis](const Tensor& g, std::span<const bool>) {
    const Tensor total = rml::Sum(g, axis, /*keep_dim=*/true);
    return std::vector<Tensor>{rml::Sub(g, rml::Mul(rml::Exp(y), total))};
  });
}

// --- Linear algebra ---

Variable MatMul(const Variable& a, const Variable& b) {
  return Record(
      linalg::MatMul(a.value(), b.value()), "MatMul", {a, b},
      [va = a.value(), vb = b.value()](const Tensor& g, std::span<const bool> needs) {
        // Promote vectors to matrices as the forward pass did, so the
        // gradient is a plain (batched) matrix product.
        const Tensor a2 = va.rank() == 1 ? va.Unsqueeze(0) : va;
        const Tensor b2 = vb.rank() == 1 ? vb.Unsqueeze(1) : vb;
        Shape out = g.shape();
        if (va.rank() == 1) out.Insert(out.rank() - (vb.rank() == 1 ? 0 : 1), 1);
        if (vb.rank() == 1) out.PushBack(1);
        const Tensor g2 = g.Reshape(out);
        Tensor ga, gb;
        if (needs[0]) {
          ga = SumTo(linalg::MatMul(g2, b2.Transpose(-2, -1)), a2.shape()).Reshape(va.shape());
        }
        if (needs[1]) {
          gb = SumTo(linalg::MatMul(a2.Transpose(-2, -1), g2), b2.shape()).Reshape(vb.shape());
        }
        return std::vector<Tensor>{ga, gb};
      });
}

// --- Views ---

Variable Reshape(const Variable& x, const Shape& shape) {
  return Record(x.value().Reshape(shape), "Reshape", {x},
                [in = x.shape()](const Tensor& g, std::span<const bool>) {
                  return std::vector<Tensor>{g.Reshape(in)};
                });
}

Variable Transpose(const Variable& x, int axis0, int axis1) {
  return Record(x.value().Transpose(axis0, axis1), "Transpose", {x},
                [axis0, axis1](const Tensor& g, std::span<const bool>) {
                  return std::vector<Tensor>{g.Transpose(axis0, axis1)};
                });
}

Variable Permute(const Variable& x, std::initializer_list<int> order) {
  const Tensor y = x.value().Permute(order);
  std::array<int, Shape::kMaxRank> inverse{};
  int i = 0;
  for (const int axis : order) {
    inverse[static_cast<std::size_t>(NormalizeAxis(axis, x.rank()))] = i++;
  }
  return Record(y, "Permute", {x}, [inverse, rank = x.rank()](const Tensor& g, auto) {
    return std::vector<Tensor>{
        g.Permute(std::span<const int>(inverse.data(), static_cast<std::size_t>(rank)))};
  });
}

namespace {

// The gradient of a view that picks out part of x: zeros, with g written
// into the picked part.
template <class Pick>
Tensor Scatter(const Tensor& g, const Shape& shape, Pick pick) {
  Tensor out = Tensor::Zeros(shape);
  pick(out).CopyFrom(g);
  return out;
}

}  // namespace

Variable Slice(const Variable& x, int axis, std::int64_t start, std::int64_t end,
               std::int64_t step) {
  return Record(x.value().Slice(axis, start, end, step), "Slice", {x},
                [shape = x.shape(), axis, start, end, step](const Tensor& g, auto) {
                  return std::vector<Tensor>{Scatter(
                      g, shape, [&](const Tensor& t) { return t.Slice(axis, start, end, step); })};
                });
}

Variable IndexSelect(const Variable& x, int axis, const Tensor& index) {
  return Record(rml::IndexSelect(x.value(), axis, index), "IndexSelect", {x},
                [shape = x.shape(), axis, index](const Tensor& g, std::span<const bool>) {
                  return std::vector<Tensor>{rml::IndexAdd(Tensor::Zeros(shape), axis, index, g)};
                });
}

Variable Select(const Variable& x, int axis, std::int64_t index) {
  return Record(x.value().Select(axis, index), "Select", {x},
                [shape = x.shape(), axis, index](const Tensor& g, std::span<const bool>) {
                  return std::vector<Tensor>{
                      Scatter(g, shape, [&](const Tensor& t) { return t.Select(axis, index); })};
                });
}

Variable Concat(std::span<const Variable> parts, int axis) {
  std::vector<Tensor> values;
  std::vector<std::int64_t> ends;
  values.reserve(parts.size());
  std::int64_t end = 0;
  for (const Variable& part : parts) {
    values.push_back(part.value());
    end += part.value().dim(axis);
    ends.push_back(end);
  }
  return MakeResult(rml::Concat(values, axis), "Concat", parts,
                    [axis, ends = std::move(ends)](const Tensor& g, std::span<const bool>) {
                      std::vector<Tensor> grads;
                      grads.reserve(ends.size());
                      std::int64_t start = 0;
                      for (const std::int64_t stop : ends) {
                        grads.push_back(g.Slice(axis, start, stop));
                        start = stop;
                      }
                      return grads;
                    });
}

Variable Squeeze(const Variable& x, int axis) {
  return Record(x.value().Squeeze(axis), "Squeeze", {x},
                [in = x.shape()](const Tensor& g, std::span<const bool>) {
                  return std::vector<Tensor>{g.Reshape(in)};
                });
}

Variable Unsqueeze(const Variable& x, int axis) {
  return Record(x.value().Unsqueeze(axis), "Unsqueeze", {x},
                [in = x.shape()](const Tensor& g, std::span<const bool>) {
                  return std::vector<Tensor>{g.Reshape(in)};
                });
}

Variable Expand(const Variable& x, const Shape& shape) {
  return Record(x.value().Expand(shape), "Expand", {x},
                [in = x.shape()](const Tensor& g, std::span<const bool>) {
                  return std::vector<Tensor>{SumTo(g, in)};
                });
}

}  // namespace rml::autograd

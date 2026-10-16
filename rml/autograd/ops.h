#ifndef RML_AUTOGRAD_OPS_H_
#define RML_AUTOGRAD_OPS_H_

// Differentiable versions of the tensor ops in rml/core/ops.h and
// rml/linalg/matmul.h. Each computes its value with the tensor op and records
// the local derivative; the comment on each op gives that derivative, with
// g the gradient arriving from the output.
// https://rayaq.ca/ml-models/derivatives-and-gradients
//
// Binary ops broadcast. The gradient of a broadcast operand is summed over
// the axes it was stretched along, since each of its elements fed every
// output element in that stretch.

#include <cstdint>
#include <initializer_list>
#include <span>

#include "rml/autograd/variable.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::autograd {

// --- Elementwise, broadcasting ---
Variable Add(const Variable& a, const Variable& b);  // da = g, db = g
Variable Sub(const Variable& a, const Variable& b);  // da = g, db = -g
Variable Mul(const Variable& a, const Variable& b);  // da = g b, db = g a
Variable Div(const Variable& a, const Variable& b);  // da = g / b, db = -g a / b^2
// Ties send the gradient to `a`.
Variable Maximum(const Variable& a, const Variable& b);
Variable Minimum(const Variable& a, const Variable& b);

Variable Add(const Variable& a, float b);
Variable Mul(const Variable& a, float b);

// --- Elementwise, unary ---
Variable Neg(const Variable& x);                        // -g
Variable Exp(const Variable& x);                        // g exp(x)
Variable Log(const Variable& x);                        // g / x
Variable Sqrt(const Variable& x);                       // g / (2 sqrt(x))
Variable Square(const Variable& x);                     // 2 g x
Variable Pow(const Variable& x, float exponent);        // g p x^(p-1)
Variable Abs(const Variable& x);                        // g sign(x); 0 at 0
Variable Tanh(const Variable& x);                       // g (1 - tanh^2)
Variable Sigmoid(const Variable& x);                    // g s (1 - s)
Variable Relu(const Variable& x);                       // g [x > 0]
Variable Silu(const Variable& x);                       // g s (1 + x (1 - s))
Variable Gelu(const Variable& x);                       // tanh approximation, see .cc
Variable Clamp(const Variable& x, float lo, float hi);  // g [lo <= x <= hi]

// --- Reductions ---
Variable Sum(const Variable& x, int axis, bool keep_dim = false);
Variable Mean(const Variable& x, int axis, bool keep_dim = false);
// Rank-0 results.
Variable SumAll(const Variable& x);
Variable MeanAll(const Variable& x);

// --- Along an axis ---
Variable Softmax(const Variable& x, int axis);     // y (g - sum(g y))
Variable LogSoftmax(const Variable& x, int axis);  // g - softmax(x) sum(g)
// Gathers along `axis` by an i32 index (see rml::IndexSelect). The gradient
// scatter-adds g back to the picked positions: dx = IndexAdd(0, axis, index, g).
Variable IndexSelect(const Variable& x, int axis, const Tensor& index);

// --- Linear algebra ---
// NumPy matmul semantics, as rml::linalg::MatMul. For C = A B:
// dA = g B^T and dB = A^T g, summed over broadcast batch axes.
Variable MatMul(const Variable& a, const Variable& b);

// --- Views ---
// Each passes the gradient back through the inverse view.
Variable Reshape(const Variable& x, const Shape& shape);
Variable Transpose(const Variable& x, int axis0, int axis1);
Variable Permute(const Variable& x, std::initializer_list<int> order);
Variable Slice(const Variable& x, int axis, std::int64_t start, std::int64_t end,
               std::int64_t step = 1);
Variable Select(const Variable& x, int axis, std::int64_t index);
Variable Squeeze(const Variable& x, int axis);
Variable Unsqueeze(const Variable& x, int axis);
Variable Expand(const Variable& x, const Shape& shape);

// Joins along `axis` (see rml::Concat); each input's gradient is its slice of g.
Variable Concat(std::span<const Variable> parts, int axis);

// --- Operators ---
inline Variable operator+(const Variable& a, const Variable& b) { return Add(a, b); }
inline Variable operator-(const Variable& a, const Variable& b) { return Sub(a, b); }
inline Variable operator*(const Variable& a, const Variable& b) { return Mul(a, b); }
inline Variable operator/(const Variable& a, const Variable& b) { return Div(a, b); }
inline Variable operator-(const Variable& x) { return Neg(x); }
inline Variable operator+(const Variable& a, float b) { return Add(a, b); }
inline Variable operator+(float a, const Variable& b) { return Add(b, a); }
inline Variable operator-(const Variable& a, float b) { return Add(a, -b); }
inline Variable operator-(float a, const Variable& b) { return Add(Neg(b), a); }
inline Variable operator*(const Variable& a, float b) { return Mul(a, b); }
inline Variable operator*(float a, const Variable& b) { return Mul(b, a); }
inline Variable operator/(const Variable& a, float b) { return Mul(a, 1.0f / b); }
inline Variable operator/(float a, const Variable& b) { return Mul(Pow(b, -1.0f), a); }

namespace internal {

// Sums `grad` down to `shape`, undoing a broadcast from `shape` to
// grad.shape().
Tensor SumTo(const Tensor& grad, const Shape& shape);

}  // namespace internal

}  // namespace rml::autograd

#endif  // RML_AUTOGRAD_OPS_H_

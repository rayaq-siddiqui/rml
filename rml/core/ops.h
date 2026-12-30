#ifndef RML_CORE_OPS_H_
#define RML_CORE_OPS_H_

// Elementwise ops and reductions over f32 tensors.
// https://rayaq.ca/ml-models/tensors-and-shapes
//
// Binary ops broadcast their operands with NumPy rules: shapes are aligned on
// the right, and a dimension of size 1 (or a missing one) stretches to match
// the other. Every op returns a new contiguous tensor and accepts any strided
// input, including views. These are the readable reference versions; the
// decode loop uses the fused kernels in rml/backend instead.

#include <cstdint>
#include <span>

#include "rml/core/tensor.h"

namespace rml {

// --- Unary ---
Tensor Neg(const Tensor& x);
Tensor Abs(const Tensor& x);
Tensor Exp(const Tensor& x);
Tensor Log(const Tensor& x);
Tensor Sqrt(const Tensor& x);
Tensor Rsqrt(const Tensor& x);
Tensor Square(const Tensor& x);
Tensor Tanh(const Tensor& x);
Tensor Sigmoid(const Tensor& x);
Tensor Relu(const Tensor& x);
// x * sigmoid(x), also called Swish.
Tensor Silu(const Tensor& x);
// The tanh approximation used by GPT-2 and most LLMs.
Tensor Gelu(const Tensor& x);
Tensor Pow(const Tensor& x, double exponent);
Tensor Clamp(const Tensor& x, double lo, double hi);
// -1, 0 or 1; NaN stays NaN.
Tensor Sign(const Tensor& x);

// --- Binary, broadcasting ---
Tensor Add(const Tensor& a, const Tensor& b);
Tensor Sub(const Tensor& a, const Tensor& b);
Tensor Mul(const Tensor& a, const Tensor& b);
Tensor Div(const Tensor& a, const Tensor& b);
Tensor Maximum(const Tensor& a, const Tensor& b);
Tensor Minimum(const Tensor& a, const Tensor& b);

Tensor Add(const Tensor& a, double b);
Tensor Mul(const Tensor& a, double b);

// --- Comparisons, broadcasting ---
// Each returns a bool mask. Type promotion turns true into 1 and false into 0,
// so a mask can be multiplied straight into another tensor.
Tensor Greater(const Tensor& a, const Tensor& b);
Tensor GreaterEqual(const Tensor& a, const Tensor& b);
Tensor Less(const Tensor& a, const Tensor& b);
Tensor LessEqual(const Tensor& a, const Tensor& b);
Tensor Equal(const Tensor& a, const Tensor& b);

// a where cond is nonzero, b elsewhere; all three broadcast together.
Tensor Where(const Tensor& cond, const Tensor& a, const Tensor& b);

// --- Reductions ---
// Each reduces over `axis` (negative counts from the end) and drops it unless
// `keep_dim`, in which case it stays with size 1 so the result broadcasts
// against the input.
Tensor Sum(const Tensor& x, int axis, bool keep_dim = false);
Tensor Mean(const Tensor& x, int axis, bool keep_dim = false);
Tensor Max(const Tensor& x, int axis, bool keep_dim = false);
Tensor Min(const Tensor& x, int axis, bool keep_dim = false);
// Index of the first maximum along `axis`, as i64.
Tensor ArgMax(const Tensor& x, int axis, bool keep_dim = false);

// Reductions over every element, as floats.
float SumAll(const Tensor& x);
float MeanAll(const Tensor& x);
float MaxAll(const Tensor& x);

// --- Normalizations along an axis ---
// exp(x - max) / sum(exp(x - max)): subtracting the max keeps exp from
// overflowing without changing the result.
Tensor Softmax(const Tensor& x, int axis);
Tensor LogSoftmax(const Tensor& x, int axis);

// --- Gather / scatter along an axis ---
// Numpy `take`: picks entries of `x` along `axis` by the i32 `index` (any shape).
// The result has shape x.shape[:axis] + index.shape + x.shape[axis+1:].
Tensor IndexSelect(const Tensor& x, int axis, const Tensor& index);
// A copy of `x` with `source` added at the picked positions; repeated indices
// accumulate. `source` has the shape IndexSelect(x, axis, index) would return.
// This is the adjoint of IndexSelect, used for its gradient.
Tensor IndexAdd(const Tensor& x, int axis, const Tensor& index, const Tensor& source);

// Joins tensors of one dtype end to end along `axis`; every other dimension
// must match. Works for any dtype.
Tensor Concat(std::span<const Tensor> parts, int axis);

// True when every element of `a` is within atol + rtol * |b| of `b`.
bool AllClose(const Tensor& a, const Tensor& b, float rtol = 1e-5f, float atol = 1e-8f);

}  // namespace rml

#endif  // RML_CORE_OPS_H_

#ifndef RML_GRAPH_KERNELS_H_
#define RML_GRAPH_KERNELS_H_

// Fast, threaded f32 kernels for the graph executor's hot ops: elementwise
// math, broadcasting binary ops, softmax, layer norm and row reductions.
//
// Each fast kernel works on contiguous rows and has a scalar reference
// (libm, double accumulation) that the tests compare it with. Loops are
// compiled once per instruction set (AVX-512, AVX2, baseline) with
// target_clones and chosen at load time, and the transcendental functions are
// branch-free polynomials so those loops vectorize. Work is split over the
// thread pool in chunks large enough to amortize a dispatch.

#include <cstdint>

#include "rml/core/thread_pool.h"

namespace rml::graph::kernels {

enum class Unary {
  kNeg,
  kAbs,
  kExp,
  kLog,
  kSqrt,
  kRsqrt,
  kTanh,
  kSigmoid,
  kRelu,
  kSilu,
  kErf,
  kGeluTanh,
  kGeluErf,
  kSin,
  kCos,
  kSquare,
  kCube,
  kReciprocal,
};

// y[i] = f(x[i]) with libm in double precision.
void UnaryRef(Unary op, const float* x, float* y, std::int64_t n);
// The same, vectorized and threaded. x and y may alias.
void UnaryFast(Unary op, const float* x, float* y, std::int64_t n, ThreadPool& pool);

// Single-value forms of the vectorizable approximations, for tests.
float FastExp(float x);
float FastTanh(float x);
float FastErf(float x);

enum class Binary { kAdd, kSub, kMul, kDiv, kMax, kMin };

// Single-threaded loops over one contiguous tile, the building blocks of
// fused elementwise programs. An operand that is not a vector is one value
// broadcast over the tile. x and y may alias.
void UnaryTile(Unary op, const float* x, float* y, std::int64_t n);
void BinaryTile(Binary op, const float* a, bool a_vector, const float* b, bool b_vector, float* y,
                std::int64_t n);

// How an operand of a [rows, n] binary op is laid out.
enum class Operand {
  kFull,    // rows x n values.
  kRow,     // n values, repeated for every row (a bias).
  kColumn,  // rows values, one per row (a per-row mean or scale).
  kScalar,  // One value.
};

void BinaryRef(Binary op, const float* a, Operand a_layout, const float* b, Operand b_layout,
               float* y, std::int64_t rows, std::int64_t n);
void BinaryFast(Binary op, const float* a, Operand a_layout, const float* b, Operand b_layout,
                float* y, std::int64_t rows, std::int64_t n, ThreadPool& pool);

// Softmax (or log-softmax) of each length-n row.
void SoftmaxRef(const float* x, float* y, std::int64_t rows, std::int64_t n, bool log);
void SoftmaxFast(const float* x, float* y, std::int64_t rows, std::int64_t n, bool log,
                 ThreadPool& pool);

// (x - mean) / sqrt(var + eps) per row, then * weight + bias when they are
// not null.
void LayerNormRef(const float* x, const float* weight, const float* bias, float* y,
                  std::int64_t rows, std::int64_t n, float eps);
void LayerNormFast(const float* x, const float* weight, const float* bias, float* y,
                   std::int64_t rows, std::int64_t n, float eps, ThreadPool& pool);

enum class Reduce { kSum, kMean, kMax, kMin };

// y[r] = reduction of row r (length n > 0).
void ReduceRowsRef(Reduce op, const float* x, float* y, std::int64_t rows, std::int64_t n);
void ReduceRowsFast(Reduce op, const float* x, float* y, std::int64_t rows, std::int64_t n,
                    ThreadPool& pool);

// y[i] = x[index[i]]; the indices must be in range.
void Gather(const float* x, const std::int32_t* index, float* y, std::int64_t n);
// Whether every index is in [0, size).
bool IndicesInRange(const std::int32_t* index, std::int64_t n, std::int64_t size);

// One image's patches as columns, for convolution by matrix product:
// cols[(c k + i) k + j][oy ow + ox] = x[c][oy stride + i - pad][ox stride + j - pad],
// or 0 outside the image. x is [channels, h, w]; cols is
// [channels k k, oh ow].
void Im2Col(const float* x, std::int64_t channels, std::int64_t h, std::int64_t w, std::int64_t k,
            std::int64_t stride, std::int64_t pad, float* cols);
// The same for the output positions [first, first + count) only (positions
// are oy ow + ox): cols is [channels k k, count].
void Im2ColPositions(const float* x, std::int64_t channels, std::int64_t h, std::int64_t w,
                     std::int64_t k, std::int64_t stride, std::int64_t pad, std::int64_t first,
                     std::int64_t count, float* cols);

// Max (or average) over k x k windows with the given stride, no padding, of
// `planes` independent h x w planes; y is planes x oh x ow.
void Pool2dRef(const float* x, std::int64_t planes, std::int64_t h, std::int64_t w, std::int64_t k,
               std::int64_t stride, bool max, float* y);
void Pool2dFast(const float* x, std::int64_t planes, std::int64_t h, std::int64_t w, std::int64_t k,
                std::int64_t stride, bool max, float* y, ThreadPool& pool);

}  // namespace rml::graph::kernels

#endif  // RML_GRAPH_KERNELS_H_

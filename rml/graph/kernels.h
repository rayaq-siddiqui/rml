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

}  // namespace rml::graph::kernels

#endif  // RML_GRAPH_KERNELS_H_

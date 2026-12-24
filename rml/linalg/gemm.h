#ifndef RML_LINALG_GEMM_H_
#define RML_LINALG_GEMM_H_

// General matrix multiply on raw f32 matrices: C = alpha * A B + beta * C.
// https://rayaq.ca/ml-models/matrix-multiplication
//
// Matrices are described by MatrixView, which carries a row and a column
// stride, so a transposed operand is just a view with its strides swapped and
// costs nothing to form. GemmRef is the scalar reference every faster kernel
// is tested against; Gemm packs its operands into panels and runs a
// register-tiled micro-kernel (AVX-512, AVX2 or portable, picked at run time),
// threaded.

#include <cstdint>
#include <span>
#include <vector>

#include "rml/core/thread_pool.h"

namespace rml::linalg {

struct MatrixView {
  const float* data = nullptr;
  std::int64_t rows = 0;
  std::int64_t cols = 0;
  std::int64_t row_stride = 0;
  std::int64_t col_stride = 1;

  float operator()(std::int64_t r, std::int64_t c) const {
    return data[r * row_stride + c * col_stride];
  }
  MatrixView Transposed() const { return {data, cols, rows, col_stride, row_stride}; }
};

// A rows x cols row-major matrix with leading dimension `ld` (>= cols).
inline MatrixView RowMajor(const float* data, std::int64_t rows, std::int64_t cols,
                           std::int64_t ld) {
  return {data, rows, cols, ld, 1};
}

// C is a.rows x b.cols, row-major with leading dimension ldc. When beta is 0, C
// is overwritten without being read, so it may hold garbage (even NaN).
// RML_CHECKs that a.cols == b.rows.
void GemmRef(MatrixView a, MatrixView b, float* c, std::int64_t ldc, float alpha = 1.0f,
             float beta = 0.0f);

// Same contract as GemmRef, with the fastest micro-kernel this CPU supports.
// Splits C across `pool`.
void Gemm(MatrixView a, MatrixView b, float* c, std::int64_t ldc, float alpha = 1.0f,
          float beta = 0.0f, ThreadPool& pool = ThreadPool::Default());

namespace internal {
enum class GemmKernel;
}  // namespace internal

// A right-hand matrix B packed once for repeated products, such as a model's
// constant weight: Gemm otherwise repacks B on every call when A has more
// rows than the streaming path takes. The packing is for the kernel chosen
// when it was made. `b` must stay alive and unchanged while this is used,
// since products with few rows read it directly.
class PackedB {
 public:
  explicit PackedB(MatrixView b);
  PackedB(MatrixView b, internal::GemmKernel kernel);

  MatrixView view() const { return b_; }
  internal::GemmKernel kernel() const { return kernel_; }
  const float* data() const { return packed_.data(); }

 private:
  MatrixView b_;
  internal::GemmKernel kernel_;
  std::vector<float> packed_;
};

// Gemm against a packed B. Same contract as Gemm; a.cols must equal b's rows.
void GemmPackedB(MatrixView a, const PackedB& b, float* c, std::int64_t ldc, float alpha = 1.0f,
                 float beta = 0.0f, ThreadPool& pool = ThreadPool::Default());

// C = A B + addends: `row` holds b.cols floats added to every row of C, `full`
// a matrix of C's shape with rows `full_stride` apart; either may be null. A
// linear layer's bias and the other summand of a recurrent cell cost no pass
// over C of their own this way.
struct GemmAddends {
  const float* row = nullptr;
  const float* full = nullptr;
  std::int64_t full_stride = 0;
};
void GemmPackedB(MatrixView a, const PackedB& b, float* c, std::int64_t ldc,
                 const GemmAddends& addends, ThreadPool& pool);

// C = the sum of A B over `terms`, plus addends. Every term has C's rows and
// columns. With few rows each tile of C takes all the terms in turn, so an RNN
// step x W + h V never stores x W.
struct GemmTerm {
  MatrixView a;
  const PackedB* b;
};
void GemmPackedB(std::span<const GemmTerm> terms, float* c, std::int64_t ldc,
                 const GemmAddends& addends, ThreadPool& pool);

// Columns [first_col, first_col + cols) of that sum, on the calling thread; `c`
// and the addends point at the first of them. For kernels that interleave a
// product with other work on its columns. first_col must be a multiple of
// kColumnUnit, and every b must pass SupportsColumns (packed for AVX-512).
inline constexpr std::int64_t kColumnUnit = 32;
bool SupportsColumns(const PackedB& b);
void GemmPackedBColumns(std::span<const GemmTerm> terms, std::int64_t first_col, std::int64_t cols,
                        float* c, std::int64_t ldc, const GemmAddends& addends);

// A left-hand matrix A packed once, for a caller that packs B itself: a
// convolution writes its patches straight into the panels the micro-kernel
// reads, instead of into a matrix that Gemm would pack again. A's columns are
// cut into slices of kDepth.
class PackedA {
 public:
  static constexpr std::int64_t kDepth = 256;

  explicit PackedA(MatrixView a);
  PackedA(MatrixView a, internal::GemmKernel kernel);

  std::int64_t rows() const { return rows_; }
  std::int64_t cols() const { return cols_; }
  // Columns of B per panel.
  std::int64_t panel_cols() const { return panel_cols_; }
  internal::GemmKernel kernel() const { return kernel_; }
  const float* data() const { return packed_.data(); }

 private:
  std::int64_t rows_;
  std::int64_t cols_;
  std::int64_t panel_cols_;
  internal::GemmKernel kernel_;
  std::vector<float> packed_;
};

// Multiplies one slice of A, its columns [p0, p0 + kc) with p0 a multiple of
// kDepth and kc = min(kDepth, a.cols() - p0), by one panel of B: `panel` holds
// B's rows [p0, p0 + kc), a.panel_cols() floats each, of which the first
// `cols` count. The slice at p0 = 0 overwrites C (a.rows() x cols) with the
// product plus bias[i] in row i (no bias if null); later ones add to C. Runs on
// the calling thread.
void GemmPanel(const PackedA& a, std::int64_t p0, const float* panel, std::int64_t cols, float* c,
               std::int64_t ldc, const float* bias);

// Whether Gemm packs B for an A of `rows` rows.
bool GemmPacksB(std::int64_t rows);
// Whether GemmPackedB reads the packed copy for an A of `rows` rows, rather
// than B itself: only then is a PackedB worth making.
bool PackedBPays(std::int64_t rows);

// GemmPanel for a B that lies scattered in memory, read in place instead of
// packed: B's row p is offsets[p] past each of two base pointers, `cols[0]`
// floats from base[0] and `cols[1]` from base[1] (each at most 16; cols[1] may
// be 0), and the results go to c[0] and c[1]. A stride-1 convolution's patches
// have this form: base points at two runs of output positions in the image and
// `offsets` lists the channels and kernel taps. Only where
// ScatteredPanelSupported(a).
struct ScatteredPanel {
  const float* base[2];
  std::int64_t cols[2];
  float* c[2];
};
bool ScatteredPanelSupported(const PackedA& a);
void GemmScatteredPanel(const PackedA& a, std::int64_t p0, const ScatteredPanel& panel,
                        const std::int64_t* offsets, std::int64_t ldc, const float* bias);

namespace internal {

// The micro-kernels behind Gemm. kAuto is the widest one the CPU supports;
// tests run each supported kernel against GemmRef.
enum class GemmKernel { kAuto, kPortable, kAvx2, kAvx512 };

bool GemmKernelSupported(GemmKernel kernel);
GemmKernel BestGemmKernel();

// Gemm with a chosen kernel; RML_CHECKs that the CPU supports it.
void GemmWithKernel(GemmKernel kernel, MatrixView a, MatrixView b, float* c, std::int64_t ldc,
                    float alpha, float beta, ThreadPool& pool);

}  // namespace internal

}  // namespace rml::linalg

#endif  // RML_LINALG_GEMM_H_

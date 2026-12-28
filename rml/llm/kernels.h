#ifndef RML_LLM_KERNELS_H_
#define RML_LLM_KERNELS_H_

// The arithmetic of one decoder step, written as plain loops over f32
// activations and weights kept in their stored format.
// https://rayaq.ca/ml-models/decoder-only-llm
//
// These are the scalar references: the fast kernels of Phase 5 are tested
// against them. Weights stay where the file mapping put them; a quantized row
// is expanded to f32 a few blocks at a time, never as a whole matrix.

#include <cstddef>
#include <cstdint>
#include <span>

#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/quant/ggml_type.h"

namespace rml::llm {

// A row-major [rows, cols] matrix in any ggml type, viewed in place. Each row
// is a whole number of blocks.
struct WeightMatrix {
  quant::GgmlType type = quant::GgmlType::kF32;
  std::int64_t rows = 0;
  std::int64_t cols = 0;
  std::span<const std::byte> data;

  std::size_t row_bytes() const;
  std::span<const std::byte> Row(std::int64_t r) const;
};

// Checks that `cols` is a whole number of blocks and `data` holds exactly
// rows * row_bytes bytes.
Expected<WeightMatrix> MakeWeightMatrix(quant::GgmlType type, std::int64_t rows, std::int64_t cols,
                                        std::span<const std::byte> data);

// Row `r` of `w` as f32 (a token embedding lookup).
void DequantizeRow(const WeightMatrix& w, std::int64_t r, std::span<float> out);

// Scratch bytes MatMul needs to quantize `n` inputs for `w`'s int8 dot
// product (rml/quant/dot.h), or 0 if `w`'s type has none.
std::size_t QuantizedInputBytes(const WeightMatrix& w, std::int64_t n);

// How products over several inputs round. kFastest may order the f32 additions
// of a block of inputs its own way; kAsSingles gives every output the bits a
// call with just that input would.
enum class Products { kFastest, kAsSingles };

// y[n, w.rows] = x[n, w.cols] · wᵀ, parallel over the rows of `w`; the call
// never allocates. When `scratch` holds QuantizedInputBytes(w, n) > 0 bytes,
// `x` is quantized into it to int8 and each output is an integer dot product
// against the weights in their stored format. Otherwise each weight row is
// expanded to f32, 256 elements at a time on the stack, and reused for every
// input, so prefill does not re-read the weights per token. With
// `accumulate`, y += x · wᵀ: a residual add folded into the product.
void MatMul(const WeightMatrix& w, const float* x, std::int64_t n, float* y, ThreadPool* pool,
            std::span<std::byte> scratch = {}, bool accumulate = false,
            Products products = Products::kFastest);

// ys[i] = x · ws[i]ᵀ for weights sharing an input width (a layer's q, k and v):
// the input is quantized once and every row of every matrix goes to the pool
// in one dispatch. Equal to one MatMul per matrix.
void MatMulMany(std::span<const WeightMatrix* const> ws, const float* x, std::int64_t n,
                std::span<float* const> ys, ThreadPool* pool, std::span<std::byte> scratch = {},
                Products products = Products::kFastest);

// The nonlinearity of a gated feed-forward network: SiLU makes SwiGLU (Llama,
// Qwen), GELU's tanh approximation makes GeGLU (Gemma).
enum class GluActivation { kSilu, kGeluTanh };

// y = act(x · gateᵀ) * (x · upᵀ), the gated half of a feed-forward network,
// with one quantization of `x` and no intermediate gate or up buffers. Equal
// to two MatMuls and Glu.
void MatMulGlu(const WeightMatrix& gate, const WeightMatrix& up, GluActivation activation,
               const float* x, std::int64_t n, float* y, ThreadPool* pool,
               std::span<std::byte> scratch = {}, Products products = Products::kFastest);
// The definition: expand a whole row, then take the dot products.
void MatMulRef(const WeightMatrix& w, const float* x, std::int64_t n, float* y);

// out = x / sqrt(mean(x²) + eps) * weight, over `size` elements.
void RmsNorm(const float* x, const float* weight, std::int64_t size, float eps, float* out);

// out = act(gate) * up, elementwise.
void Glu(GluActivation activation, const float* gate, const float* up, std::int64_t size,
         float* out);

// In-place softmax over `size` elements.
void Softmax(float* x, std::int64_t size);

}  // namespace rml::llm

#endif  // RML_LLM_KERNELS_H_

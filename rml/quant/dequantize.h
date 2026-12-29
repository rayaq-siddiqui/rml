#ifndef RML_QUANT_DEQUANTIZE_H_
#define RML_QUANT_DEQUANTIZE_H_

// Reference conversions between f32 and ggml's quantized block formats.
// https://rayaq.ca/ml-models/quantization
//
// These are the scalar definitions every optimized kernel is tested against:
// one block at a time, written to mirror the format description in
// rml/quant/blocks.h rather than to be fast.

#include <cstddef>
#include <span>

#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/quant/ggml_type.h"

namespace rml::quant {

// Converts `dst.size()` elements of `type` from `src` (whole blocks, packed
// back to back) into f32. Handles F32, F16, BF16 and every quantized type.
// InvalidArgument if the sizes disagree, Unsupported for integer types.
Status DequantizeRow(GgmlType type, std::span<const std::byte> src, std::span<float> dst);

// A new contiguous f32 tensor of `shape` from row-major `src`.
Expected<Tensor> Dequantize(GgmlType type, std::span<const std::byte> src, const Shape& shape);

// Round-to-nearest quantization, as ggml's reference does it. `src.size()`
// must be a multiple of 32 and `dst` must hold src.size() / 32 blocks.
// Q8_0: d = max|x| / 127. Q4_0: d = -x_m / 8, where x_m is the value of
// largest magnitude, so that x_m maps exactly onto q = 0.
void QuantizeRowQ8_0(std::span<const float> src, std::span<BlockQ8_0> dst);
void QuantizeRowQ4_0(std::span<const float> src, std::span<BlockQ4_0> dst);

// Q8_0 blocks as Q4_0 ones, fast enough to run on a whole model as it loads.
// Every value is within a Q4_0 step of the original. Whole blocks, equally many.
void RequantizeQ8_0ToQ4_0(std::span<const std::byte> src, std::span<std::byte> dst);
// The same to Q4_K, whose blocks take 8 of Q8_0's. Each 32 elements get the
// scale and minimum that fit their rounded values best.
void RequantizeQ8_0ToQ4_K(std::span<const std::byte> src, std::span<std::byte> dst);

}  // namespace rml::quant

#endif  // RML_QUANT_DEQUANTIZE_H_

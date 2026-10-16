#ifndef RML_QUANT_GGML_TYPE_H_
#define RML_QUANT_GGML_TYPE_H_

// ggml's tensor element types and their block layouts.
// https://rayaq.ca/ml-models/quantization
//
// A quantized type stores a row as fixed-size blocks: 32 elements for the
// legacy types (Q4_0 ... Q8_1) and 256 for the K-quants (Q2_K ... Q8_K),
// each block holding its own scale(s) next to the packed integers. Rows are
// always whole blocks, so a row of n elements takes n / elems * bytes bytes.

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace rml::quant {

// Numbered as in ggml, which is how GGUF files name them.
enum class GgmlType : std::uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ4_0 = 2,
  kQ4_1 = 3,
  kQ5_0 = 6,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ8_1 = 9,
  kQ2_K = 10,
  kQ3_K = 11,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kQ8_K = 15,
  kI8 = 24,
  kI16 = 25,
  kI32 = 26,
  kI64 = 27,
  kF64 = 28,
  kBF16 = 30,
};

// False for type ids whose block layout is not known here.
bool GgmlTypeIsKnown(std::uint32_t type);
std::string_view GgmlTypeName(GgmlType type);
// Elements per block (1, 32 or 256) and bytes per block; 0 for unknown types.
std::size_t GgmlBlockElems(GgmlType type);
std::size_t GgmlBlockBytes(GgmlType type);

}  // namespace rml::quant

#endif  // RML_QUANT_GGML_TYPE_H_

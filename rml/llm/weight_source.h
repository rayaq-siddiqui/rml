#ifndef RML_LLM_WEIGHT_SOURCE_H_
#define RML_LLM_WEIGHT_SOURCE_H_

// A model's tensors by their GGUF names, whichever file format holds them.
// https://rayaq.ca/ml-models/decoder-only-llm
//
// GGUF names ("blk.3.attn_q.weight") are the common vocabulary: a Hugging
// Face checkpoint is read through the matching name
// ("model.layers.3.self_attn.q_proj.weight"). Matrices are views into the
// mapped files; only norm weights and biases, which are small, are copied
// out as f32.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/gguf.h"
#include "rml/io/safetensors_model.h"
#include "rml/llm/kernels.h"
#include "rml/quant/ggml_type.h"

namespace rml::llm {

// The three projections of a SwiGLU feed-forward network.
enum class FfnPart { kGate, kUp, kDown };

class WeightSource {
 public:
  static WeightSource FromGguf(io::GgufReader gguf);
  // `architecture` (a Hugging Face model_type) selects the expert names.
  static WeightSource FromSafetensors(io::SafetensorsModel model, std::string architecture);

  bool is_gguf() const { return gguf_ != nullptr; }
  bool Contains(const std::string& name) const;
  // The name a lookup of `name` reads in the underlying file.
  std::string FileName(const std::string& name) const;

  // NotFound if missing, InvalidArgument unless it is [rows, cols].
  Expected<WeightMatrix> Matrix(const std::string& name, std::int64_t rows,
                                std::int64_t cols) const;
  // One expert's projection: a slice of GGUF's stacked [experts, rows, cols]
  // tensor, or Hugging Face's per-expert matrix.
  Expected<WeightMatrix> ExpertMatrix(std::int64_t layer, FfnPart part, std::int64_t expert,
                                      std::int64_t rows, std::int64_t cols) const;
  // A vector of `size` elements, converted to f32.
  Expected<std::vector<float>> Vector(const std::string& name, std::int64_t size) const;

 private:
  struct RawTensor {
    Shape shape;
    quant::GgmlType type;
    std::span<const std::byte> bytes;
    Tensor owner;  // Safetensors only: may be a copy that `bytes` points into.
  };

  WeightSource() = default;
  Expected<RawTensor> Raw(const std::string& file_name) const;
  Expected<WeightMatrix> View(const std::string& name, std::int64_t num_matrices, std::int64_t rows,
                              std::int64_t cols) const;

  std::shared_ptr<const io::GgufReader> gguf_;
  std::shared_ptr<const io::SafetensorsModel> safetensors_;
  // Copies of tensors a safetensors file stores misaligned, which the matrices
  // handed out point into.
  std::shared_ptr<std::vector<Tensor>> copies_ = std::make_shared<std::vector<Tensor>>();
  std::string architecture_;
};

}  // namespace rml::llm

#endif  // RML_LLM_WEIGHT_SOURCE_H_

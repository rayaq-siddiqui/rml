#include "rml/llm/weight_source.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/gguf.h"
#include "rml/io/safetensors_model.h"
#include "rml/llm/kernels.h"
#include "rml/quant/dequantize.h"
#include "rml/quant/ggml_type.h"

namespace rml::llm {
namespace {

using quant::GgmlType;

struct NamePair {
  std::string_view gguf;
  std::string_view hf;
};

// Per-block tensor names, after "blk.N." and "model.layers.N.".
constexpr NamePair kBlockNames[] = {
    {"attn_norm.weight", "input_layernorm.weight"},
    {"attn_q.weight", "self_attn.q_proj.weight"},
    {"attn_k.weight", "self_attn.k_proj.weight"},
    {"attn_v.weight", "self_attn.v_proj.weight"},
    {"attn_q.bias", "self_attn.q_proj.bias"},
    {"attn_k.bias", "self_attn.k_proj.bias"},
    {"attn_v.bias", "self_attn.v_proj.bias"},
    {"attn_output.weight", "self_attn.o_proj.weight"},
    {"attn_q_norm.weight", "self_attn.q_norm.weight"},
    {"attn_k_norm.weight", "self_attn.k_norm.weight"},
    {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"ffn_gate.weight", "mlp.gate_proj.weight"},
    {"ffn_up.weight", "mlp.up_proj.weight"},
    {"ffn_down.weight", "mlp.down_proj.weight"},
};

// Gemma's sandwich norms; the rest of its names match the table above.
constexpr NamePair kGemmaBlockNames[] = {
    {"post_attention_norm.weight", "post_attention_layernorm.weight"},
    {"ffn_norm.weight", "pre_feedforward_layernorm.weight"},
    {"post_ffw_norm.weight", "post_feedforward_layernorm.weight"},
};

constexpr NamePair kGlobalNames[] = {
    {"token_embd.weight", "model.embed_tokens.weight"},
    {"output_norm.weight", "model.norm.weight"},
    {"output.weight", "lm_head.weight"},
};

bool IsGemma(std::string_view architecture) { return architecture == "gemma3_text"; }

std::string HfName(const std::string& name, const std::string& architecture) {
  for (const NamePair& pair : kGlobalNames) {
    if (name == pair.gguf) return std::string(pair.hf);
  }
  if (!name.starts_with("blk.")) return name;
  const std::size_t dot = name.find('.', 4);
  if (dot == std::string::npos) return name;
  const std::string prefix = "model.layers." + name.substr(4, dot - 4) + ".";
  const std::string_view rest = std::string_view(name).substr(dot + 1);
  if (rest == "ffn_gate_inp.weight") {
    return prefix +
           (architecture == "mixtral" ? "block_sparse_moe.gate.weight" : "mlp.gate.weight");
  }
  if (IsGemma(architecture)) {
    for (const NamePair& pair : kGemmaBlockNames) {
      if (rest == pair.gguf) return prefix + std::string(pair.hf);
    }
  }
  for (const NamePair& pair : kBlockNames) {
    if (rest == pair.gguf) return prefix + std::string(pair.hf);
  }
  return name;
}

Expected<GgmlType> GgmlTypeOf(DType dtype) {
  switch (dtype) {
    case DType::kF32:
      return GgmlType::kF32;
    case DType::kF16:
      return GgmlType::kF16;
    case DType::kBF16:
      return GgmlType::kBF16;
    default:
      return UnsupportedError("weights must be f32, f16 or bf16");
  }
}

std::string ShapeString(const Shape& shape) {
  std::string out = "[";
  for (int i = 0; i < shape.rank(); ++i) {
    out += (i > 0 ? ", " : "") + std::to_string(shape[i]);
  }
  return out + "]";
}

}  // namespace

WeightSource WeightSource::FromGguf(io::GgufReader gguf) {
  WeightSource source;
  source.gguf_ = std::make_shared<const io::GgufReader>(std::move(gguf));
  return source;
}

WeightSource WeightSource::FromSafetensors(io::SafetensorsModel model, std::string architecture) {
  WeightSource source;
  source.safetensors_ = std::make_shared<const io::SafetensorsModel>(std::move(model));
  source.architecture_ = std::move(architecture);
  return source;
}

std::string WeightSource::FileName(const std::string& name) const {
  return is_gguf() ? name : HfName(name, architecture_);
}

bool WeightSource::Contains(const std::string& name) const {
  return is_gguf() ? gguf_->Info(name).has_value() : safetensors_->Contains(FileName(name));
}

Expected<WeightSource::RawTensor> WeightSource::Raw(const std::string& file_name) const {
  RawTensor raw;
  if (is_gguf()) {
    RML_ASSIGN_OR_RETURN(const io::GgufTensorInfo info, gguf_->Info(file_name));
    RML_ASSIGN_OR_RETURN(raw.bytes, gguf_->Bytes(file_name));
    raw.shape = info.shape;
    raw.type = info.type;
    return raw;
  }
  RML_ASSIGN_OR_RETURN(raw.owner, safetensors_->Get(file_name));
  const Tensor& tensor = raw.owner;
  RML_ASSIGN_OR_RETURN(raw.type, GgmlTypeOf(tensor.dtype()));
  raw.shape = tensor.shape();
  raw.bytes = {tensor.raw_data(),
               static_cast<std::size_t>(tensor.numel()) * DTypeBlockBytes(tensor.dtype())};
  return raw;
}

Expected<WeightMatrix> WeightSource::View(const std::string& name, std::int64_t num_matrices,
                                          std::int64_t rows, std::int64_t cols) const {
  const std::string file_name = FileName(name);
  Shape expected = num_matrices > 0 ? Shape{num_matrices, rows, cols} : Shape{rows, cols};
  RML_ASSIGN_OR_RETURN(const RawTensor raw, Raw(file_name));
  if (raw.shape != expected) {
    return InvalidArgumentError(file_name + " has shape " + ShapeString(raw.shape) + ", expected " +
                                ShapeString(expected));
  }
  if (raw.owner.defined()) copies_->push_back(raw.owner);
  return MakeWeightMatrix(raw.type, std::max<std::int64_t>(num_matrices, 1) * rows, cols,
                          raw.bytes);
}

Expected<WeightMatrix> WeightSource::Matrix(const std::string& name, std::int64_t rows,
                                            std::int64_t cols) const {
  return View(name, 0, rows, cols);
}

Expected<WeightMatrix> WeightSource::ExpertMatrix(std::int64_t layer, FfnPart part,
                                                  std::int64_t expert, std::int64_t rows,
                                                  std::int64_t cols) const {
  const std::string blk = std::to_string(layer);
  if (is_gguf()) {
    constexpr std::string_view kNames[] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    const std::string name =
        "blk." + blk + "." + std::string(kNames[static_cast<int>(part)]) + ".weight";
    RML_ASSIGN_OR_RETURN(const io::GgufTensorInfo info, gguf_->Info(name));
    if (info.shape.rank() != 3 || expert >= info.shape[0]) {
      return InvalidArgumentError(name + " does not hold expert " + std::to_string(expert));
    }
    RML_ASSIGN_OR_RETURN(WeightMatrix all, View(name, info.shape[0], rows, cols));
    const std::size_t bytes = static_cast<std::size_t>(rows) * all.row_bytes();
    return MakeWeightMatrix(all.type, rows, cols,
                            all.data.subspan(static_cast<std::size_t>(expert) * bytes, bytes));
  }
  std::string name = "model.layers." + blk + ".";
  if (architecture_ == "mixtral") {
    constexpr std::string_view kNames[] = {"w1", "w3", "w2"};
    name += "block_sparse_moe.experts." + std::to_string(expert) + "." +
            std::string(kNames[static_cast<int>(part)]) + ".weight";
  } else {
    constexpr std::string_view kNames[] = {"gate_proj", "up_proj", "down_proj"};
    name += "mlp.experts." + std::to_string(expert) + "." +
            std::string(kNames[static_cast<int>(part)]) + ".weight";
  }
  return View(name, 0, rows, cols);
}

Expected<std::vector<float>> WeightSource::Vector(const std::string& name,
                                                  std::int64_t size) const {
  const std::string file_name = FileName(name);
  RML_ASSIGN_OR_RETURN(const RawTensor raw, Raw(file_name));
  if (raw.shape != Shape{size}) {
    return InvalidArgumentError(file_name + " has shape " + ShapeString(raw.shape) +
                                ", expected [" + std::to_string(size) + "]");
  }
  std::vector<float> values(static_cast<std::size_t>(size));
  RML_RETURN_IF_ERROR(quant::DequantizeRow(raw.type, raw.bytes, values));
  // Gemma's RMSNorm scales by (1 + w); GGUF converters store 1 + w, so the
  // Hugging Face weights get the same offset here.
  if (!is_gguf() && IsGemma(architecture_) && name.ends_with("norm.weight")) {
    for (float& v : values) {
      v += 1.0f;
    }
  }
  return values;
}

}  // namespace rml::llm

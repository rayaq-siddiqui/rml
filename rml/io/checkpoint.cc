#include "rml/io/checkpoint.h"

#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/safetensors.h"
#include "rml/nn/module.h"
#include "rml/optim/optimizer.h"

namespace rml::io {
namespace {

constexpr std::string_view kModelPrefix = "model.";
constexpr std::string_view kOptimPrefix = "optim.";

std::vector<std::pair<std::string, Tensor>> ModelTensors(const nn::Module& model) {
  std::vector<std::pair<std::string, Tensor>> out;
  for (const auto& [name, param] : model.NamedParameters()) {
    out.emplace_back(std::string(kModelPrefix) + name, param.value());
  }
  for (const auto& [name, buffer] : model.NamedBuffers()) {
    out.emplace_back(std::string(kModelPrefix) + name, buffer);
  }
  return out;
}

}  // namespace

Status SaveCheckpoint(const std::string& path, const nn::Module& model,
                      const optim::Optimizer* optimizer, const Metadata& metadata) {
  NamedTensors tensors = ModelTensors(model);
  if (optimizer != nullptr) {
    for (auto& [name, state] : optimizer->NamedState()) {
      tensors.emplace_back(std::string(kOptimPrefix) + name, std::move(state));
    }
  }
  return WriteSafetensors(path, tensors, metadata);
}

Expected<Metadata> LoadCheckpoint(const std::string& path, nn::Module& model,
                                  optim::Optimizer* optimizer) {
  Expected<SafetensorsReader> reader = SafetensorsReader::Open(path);
  if (!reader) return reader.status();

  std::set<std::string> expected;
  for (const auto& [key, target] : ModelTensors(model)) {
    expected.insert(key);
    Expected<Tensor> saved = reader->Get(key);
    if (!saved) return NotFoundError(path + ": checkpoint has no " + key);
    if (saved->dtype() != target.dtype() || saved->shape() != target.shape()) {
      return InvalidArgumentError(path + ": " + key + " does not match the model's shape or dtype");
    }
    target.CopyFrom(*saved);
  }

  std::vector<std::pair<std::string, Tensor>> optim_state;
  for (const std::string& name : reader->names()) {
    if (name.starts_with(kModelPrefix)) {
      if (!expected.contains(name)) {
        return InvalidArgumentError(path + ": " + name + " is not in the model");
      }
    } else if (name.starts_with(kOptimPrefix)) {
      if (optimizer != nullptr) {
        RML_ASSIGN_OR_RETURN(Tensor state, reader->Get(name));
        optim_state.emplace_back(name.substr(kOptimPrefix.size()), std::move(state));
      }
    } else {
      return InvalidArgumentError(path + ": unexpected checkpoint entry " + name);
    }
  }
  if (optimizer != nullptr) {
    if (optim_state.empty()) return NotFoundError(path + ": checkpoint has no optimizer state");
    RML_RETURN_IF_ERROR(optimizer->LoadState(optim_state));
  }
  return reader->metadata();
}

}  // namespace rml::io

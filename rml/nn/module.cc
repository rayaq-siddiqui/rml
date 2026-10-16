#include "rml/nn/module.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/tensor.h"

namespace rml::nn {

std::vector<std::pair<std::string, Variable>> Module::NamedParameters() const {
  std::vector<std::pair<std::string, Variable>> out;
  CollectParameters("", out);
  return out;
}

std::vector<Variable> Module::Parameters() const {
  std::vector<Variable> out;
  for (auto& [name, param] : NamedParameters()) out.push_back(param);
  return out;
}

std::int64_t Module::NumParameters() const {
  std::int64_t n = 0;
  for (const Variable& p : Parameters()) n += p.numel();
  return n;
}

std::vector<std::pair<std::string, Tensor>> Module::NamedBuffers() const {
  std::vector<std::pair<std::string, Tensor>> out;
  CollectBuffers("", out);
  return out;
}

void Module::Train(bool training) {
  training_ = training;
  for (auto& [name, child] : children_) child->Train(training);
}

void Module::ZeroGrad() {
  for (Variable& p : Parameters()) p.ZeroGrad();
}

Variable Module::RegisterParameter(std::string name, Tensor value) {
  for (const auto& [existing, param] : parameters_) {
    RML_CHECK(existing != name, "parameter '" + name + "' registered twice");
  }
  Variable param(std::move(value), /*requires_grad=*/true);
  parameters_.emplace_back(std::move(name), param);
  return param;
}

Tensor Module::RegisterBuffer(std::string name, Tensor value) {
  buffers_.emplace_back(std::move(name), value);
  return value;
}

void Module::CollectParameters(const std::string& prefix,
                               std::vector<std::pair<std::string, Variable>>& out) const {
  for (const auto& [name, param] : parameters_) out.emplace_back(prefix + name, param);
  for (const auto& [name, child] : children_) child->CollectParameters(prefix + name + ".", out);
}

void Module::CollectBuffers(const std::string& prefix,
                            std::vector<std::pair<std::string, Tensor>>& out) const {
  for (const auto& [name, buffer] : buffers_) out.emplace_back(prefix + name, buffer);
  for (const auto& [name, child] : children_) child->CollectBuffers(prefix + name + ".", out);
}

void CopyParameters(const Module& from, Module& to) {
  const auto source = from.NamedParameters();
  const auto destination = to.NamedParameters();
  RML_CHECK(source.size() == destination.size(), "CopyParameters: parameter counts differ");
  for (std::size_t i = 0; i < source.size(); ++i) {
    RML_CHECK(source[i].first == destination[i].first, "CopyParameters: parameter names differ");
    destination[i].second.value().CopyFrom(source[i].second.value());
  }
  const auto source_buffers = from.NamedBuffers();
  const auto destination_buffers = to.NamedBuffers();
  RML_CHECK(source_buffers.size() == destination_buffers.size(),
            "CopyParameters: buffer counts differ");
  for (std::size_t i = 0; i < source_buffers.size(); ++i) {
    RML_CHECK(source_buffers[i].first == destination_buffers[i].first,
              "CopyParameters: buffer names differ");
    destination_buffers[i].second.CopyFrom(source_buffers[i].second);
  }
}

Sequential::Sequential(std::vector<std::shared_ptr<UnaryModule>> layers) {
  for (auto& layer : layers) Append(std::move(layer));
}

void Sequential::Append(std::shared_ptr<UnaryModule> layer) {
  RML_CHECK(layer != nullptr, "Sequential::Append got a null layer");
  layers_.push_back(RegisterModule(std::to_string(layers_.size()), std::move(layer)));
}

Variable Sequential::Forward(const Variable& x) {
  Variable h = x;
  for (auto& layer : layers_) h = layer->Forward(h);
  return h;
}

}  // namespace rml::nn

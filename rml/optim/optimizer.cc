#include "rml/optim/optimizer.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::optim {

Optimizer::Optimizer(std::vector<Variable> params, float lr) : params_(std::move(params)), lr_(lr) {
  RML_CHECK(lr >= 0, "learning rate must be non-negative");
  for (const Variable& p : params_) {
    RML_CHECK(p.defined() && p.is_leaf() && p.requires_grad(),
              "optimizer parameters must be leaves that require grad");
    RML_CHECK(p.value().dtype() == DType::kF32 && p.value().IsContiguous(),
              "optimizer parameters must be contiguous f32");
  }
}

void Optimizer::Step() {
  ++step_count_;
  for (std::size_t i = 0; i < params_.size(); ++i) {
    const Tensor& grad = params_[i].grad();
    if (!grad.defined()) continue;
    const Tensor g = grad.Contiguous();
    Update(i, params_[i].value().data<float>(), g.data<float>(), g.numel());
  }
}

void Optimizer::ZeroGrad() {
  for (Variable& p : params_) p.ZeroGrad();
}

int Optimizer::AddSlot(std::string name) {
  slots_.push_back({std::move(name), std::vector<Tensor>(params_.size())});
  return static_cast<int>(slots_.size()) - 1;
}

float* Optimizer::State(int slot, std::size_t index) {
  Tensor& buffer = slots_[slot].buffers[index];
  if (!buffer.defined()) buffer = Tensor::Zeros(params_[index].shape());
  return buffer.data<float>();
}

bool Optimizer::IsFresh(int slot, std::size_t index) const {
  return !slots_[slot].buffers[index].defined();
}

std::vector<std::pair<std::string, Tensor>> Optimizer::NamedState() const {
  std::vector<std::pair<std::string, Tensor>> state;
  state.emplace_back("step", Tensor::Scalar(static_cast<float>(step_count_)));
  for (const Slot& slot : slots_) {
    for (std::size_t i = 0; i < slot.buffers.size(); ++i) {
      if (slot.buffers[i].defined()) {
        state.emplace_back(slot.name + "." + std::to_string(i), slot.buffers[i]);
      }
    }
  }
  return state;
}

Status Optimizer::LoadState(std::span<const std::pair<std::string, Tensor>> state) {
  for (const auto& [name, tensor] : state) {
    if (name == "step") {
      step_count_ = static_cast<std::int64_t>(tensor.Item());
      continue;
    }
    const std::size_t dot = name.rfind('.');
    const std::string slot_name = name.substr(0, dot);
    const std::string digits = dot == std::string::npos ? "" : name.substr(dot + 1);
    Slot* slot = nullptr;
    for (Slot& s : slots_) {
      if (s.name == slot_name) slot = &s;
    }
    if (slot == nullptr || digits.empty() ||
        digits.find_first_not_of("0123456789") != std::string::npos) {
      return InvalidArgumentError("unknown optimizer state " + name);
    }
    const std::size_t index = std::stoul(digits);
    if (index >= params_.size() || tensor.dtype() != DType::kF32 ||
        tensor.shape() != params_[index].shape()) {
      return InvalidArgumentError("optimizer state " + name + " does not fit parameter " + digits);
    }
    slot->buffers[index] = tensor.Clone();
  }
  return OkStatus();
}

}  // namespace rml::optim

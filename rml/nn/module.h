#ifndef RML_NN_MODULE_H_
#define RML_NN_MODULE_H_

// The building block of a neural network: an object that owns trainable
// parameters and child modules, and knows whether it is training.
// https://rayaq.ca/ml-models/neurons-and-layers
//
// A module registers its parameters and children in its constructor. The
// registry gives every parameter a dotted path ("blocks.0.attn.qkv.weight"),
// which is what optimizers iterate over and what checkpoints are keyed by.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"

namespace rml::nn {

using autograd::Variable;

class Module {
 public:
  virtual ~Module() = default;
  Module(const Module&) = delete;
  Module& operator=(const Module&) = delete;

  // Every parameter of this module and its descendants, depth first, in
  // registration order. The Variables share state with the module's own, so
  // an optimizer updating them updates the module.
  std::vector<std::pair<std::string, Variable>> NamedParameters() const;
  std::vector<Variable> Parameters() const;
  std::int64_t NumParameters() const;

  // Non-trainable state that belongs in a checkpoint (running statistics,
  // fixed tables), keyed like parameters.
  std::vector<std::pair<std::string, Tensor>> NamedBuffers() const;

  // Training mode switches the behaviour of layers such as Dropout; it
  // propagates to every descendant.
  void Train(bool training = true);
  void Eval() { Train(false); }
  bool is_training() const { return training_; }

  void ZeroGrad();

 protected:
  Module() = default;

  Variable RegisterParameter(std::string name, Tensor value);
  Tensor RegisterBuffer(std::string name, Tensor value);
  template <class M>
  std::shared_ptr<M> RegisterModule(std::string name, std::shared_ptr<M> module) {
    children_.emplace_back(std::move(name), module);
    return module;
  }

 private:
  void CollectParameters(const std::string& prefix,
                         std::vector<std::pair<std::string, Variable>>& out) const;
  void CollectBuffers(const std::string& prefix,
                      std::vector<std::pair<std::string, Tensor>>& out) const;

  std::vector<std::pair<std::string, Variable>> parameters_;
  std::vector<std::pair<std::string, Tensor>> buffers_;
  std::vector<std::pair<std::string, std::shared_ptr<Module>>> children_;
  bool training_ = true;
};

// Copies every parameter and buffer of `from` into `to`, which must have the
// same names and shapes: how a pretrained model's weights seed a new copy.
void CopyParameters(const Module& from, Module& to);

// A module mapping one input to one output, the shape Sequential composes.
class UnaryModule : public Module {
 public:
  virtual Variable Forward(const Variable& x) = 0;
  Variable operator()(const Variable& x) { return Forward(x); }
};

// Applies its children in order. Children are named "0", "1", ...
class Sequential : public UnaryModule {
 public:
  Sequential() = default;
  explicit Sequential(std::vector<std::shared_ptr<UnaryModule>> layers);

  void Append(std::shared_ptr<UnaryModule> layer);
  std::size_t size() const { return layers_.size(); }
  UnaryModule& operator[](std::size_t i) { return *layers_[i]; }

  Variable Forward(const Variable& x) override;

 private:
  std::vector<std::shared_ptr<UnaryModule>> layers_;
};

// Wraps a parameter-free function (an activation, a reshape) as a module.
class Lambda : public UnaryModule {
 public:
  explicit Lambda(std::function<Variable(const Variable&)> fn) : fn_(std::move(fn)) {}
  Variable Forward(const Variable& x) override { return fn_(x); }

 private:
  std::function<Variable(const Variable&)> fn_;
};

}  // namespace rml::nn

#endif  // RML_NN_MODULE_H_

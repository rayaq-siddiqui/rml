#ifndef RML_AUTOGRAD_VARIABLE_H_
#define RML_AUTOGRAD_VARIABLE_H_

// Reverse-mode automatic differentiation.
// https://rayaq.ca/ml-models/derivatives-and-gradients
// https://rayaq.ca/ml-models/chain-rule
// https://rayaq.ca/ml-models/backpropagation
// https://rayaq.ca/ml-models/computation-graphs
//
// A Variable is a Tensor plus what autograd needs to differentiate through it.
// Every op on Variables that require grad records a Node: the function that
// maps the gradient of the op's output to the gradients of its inputs, and
// edges to the Nodes that produced those inputs. Backward() walks this graph
// from the output in reverse topological order, applying the chain rule at
// each Node and summing the gradients that reach the same Node along
// different paths. Leaves (Variables created by the user) accumulate their
// gradient into grad().
//
// The graph is built as the forward pass runs ("define by run"), so ordinary
// C++ control flow decides its shape. Backward frees each Node's saved
// tensors unless retain_graph is set, as PyTorch does.

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::autograd {

class Node;
struct VariableImpl;

// Maps a gradient to a replacement; return an undefined Tensor to keep it.
using Hook = std::function<Tensor(const Tensor& grad)>;

// Signature of an op's backward function: given the gradient of the output
// and which inputs need a gradient, return one gradient per input (an
// undefined Tensor for inputs that need none).
using BackwardFn =
    std::function<std::vector<Tensor>(const Tensor& grad, std::span<const bool> needs_grad)>;

class Variable {
 public:
  // An undefined Variable; defined() is false.
  Variable() = default;
  // A leaf. With requires_grad, Backward() accumulates into grad().
  explicit Variable(Tensor value, bool requires_grad = false);

  bool defined() const { return impl_ != nullptr; }
  const Tensor& value() const;
  const Shape& shape() const { return value().shape(); }
  int rank() const { return value().rank(); }
  std::int64_t dim(int axis) const { return value().dim(axis); }
  std::int64_t numel() const { return value().numel(); }
  float Item() const { return value().Item(); }

  bool requires_grad() const;
  // Only for leaves: the gradient of a non-leaf is decided by its inputs.
  void set_requires_grad(bool requires_grad);
  // True for Variables not produced by a recorded op.
  bool is_leaf() const;
  // The Node that produced this Variable; null for leaves.
  const std::shared_ptr<Node>& grad_fn() const;

  // The accumulated gradient of a leaf (or a non-leaf after RetainGrad), or
  // an undefined Tensor if no gradient has reached it yet.
  const Tensor& grad() const;
  // Drops the gradient, so the next Backward() starts from zero.
  void ZeroGrad();
  // Overwrites the gradient, e.g. for clipping in an optimizer.
  void set_grad(Tensor grad);

  // Backpropagates from this one-element Variable, seeding with 1.
  void Backward(bool retain_graph = false) const;
  // Backpropagates `grad`, the gradient of some scalar with respect to this
  // Variable; it must have this Variable's shape.
  void Backward(const Tensor& grad, bool retain_graph = false) const;

  // A leaf sharing this Variable's storage, cut from the graph.
  Variable Detach() const;
  // Calls `hook` on this Variable's gradient each time one is computed,
  // before it is used or accumulated.
  void RegisterHook(Hook hook);
  // Keeps the gradient of a non-leaf in grad() after Backward().
  void RetainGrad();

 private:
  friend Variable MakeResult(Tensor, std::string, std::span<const Variable>, BackwardFn);
  friend std::shared_ptr<Node> GradientEdge(const Variable& v);
  std::shared_ptr<VariableImpl> impl_;
};

// One step of the backward pass. Each Node maps the gradient of its single
// output to one gradient per input; next_functions()[i] is the Node that
// receives input i's gradient, or null when input i does not require grad.
class Node {
 public:
  virtual ~Node() = default;
  Node(const Node&) = delete;
  Node& operator=(const Node&) = delete;

  const std::string& name() const { return name_; }
  std::span<const std::shared_ptr<Node>> next_functions() const { return next_; }
  // The input shapes, used to check the gradients Backward returns.
  std::span<const Shape> input_shapes() const { return input_shapes_; }
  void RegisterPreHook(Hook hook) { pre_hooks_.push_back(std::move(hook)); }

  // Runs the pre-hooks on `grad`, then Backward.
  std::vector<Tensor> Apply(const Tensor& grad);
  // Drops the tensors saved for the backward pass.
  virtual void Release() {}

 protected:
  Node(std::string name, std::vector<std::shared_ptr<Node>> next, std::vector<Shape> input_shapes);
  virtual std::vector<Tensor> Backward(const Tensor& grad) = 0;

 private:
  std::string name_;
  std::vector<std::shared_ptr<Node>> next_;
  std::vector<Shape> input_shapes_;
  std::vector<Hook> pre_hooks_;
};

// Wraps `value`, the result of op `name` on `inputs`. When grad mode is on
// and any input requires grad, the result gets a Node that calls `backward`;
// otherwise it is a plain leaf and `backward` is dropped. Every differentiable
// op, built-in or user-defined, goes through here.
Variable MakeResult(Tensor value, std::string name, std::span<const Variable> inputs,
                    BackwardFn backward);

// The Node that receives `v`'s gradient: its grad_fn, the gradient
// accumulator of a leaf that requires grad, or null.
std::shared_ptr<Node> GradientEdge(const Variable& v);

// --- Grad mode ---
// Recording is on by default and is per thread.
bool IsGradEnabled();

// Turns recording off for its lifetime, e.g. for evaluation or for the
// parameter update in an optimizer.
class NoGradGuard {
 public:
  NoGradGuard();
  ~NoGradGuard();
  NoGradGuard(const NoGradGuard&) = delete;
  NoGradGuard& operator=(const NoGradGuard&) = delete;

 private:
  bool previous_;
};

}  // namespace rml::autograd

#endif  // RML_AUTOGRAD_VARIABLE_H_

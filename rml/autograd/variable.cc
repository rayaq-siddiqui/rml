#include "rml/autograd/variable.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::autograd {

struct VariableImpl {
  Tensor value;
  Tensor grad;
  bool requires_grad = false;
  bool retains_grad = false;
  std::shared_ptr<Node> grad_fn;
  // The leaf's gradient accumulator, shared by every graph built on the leaf
  // while one is alive. Weak so the leaf does not keep its graph alive.
  std::weak_ptr<Node> accumulator;
  std::vector<Hook> hooks;
};

namespace {

thread_local bool grad_enabled = true;

void AccumulateInto(Tensor& slot, const Tensor& grad) {
  // Clone the first gradient: it may be shared with another branch of the
  // graph, and the owner of `slot` is allowed to modify it in place.
  slot = slot.defined() ? rml::Add(slot, grad) : grad.Clone();
}

class FunctionNode final : public Node {
 public:
  FunctionNode(std::string name, std::vector<std::shared_ptr<Node>> next,
               std::vector<Shape> input_shapes, BackwardFn backward)
      : Node(std::move(name), std::move(next), std::move(input_shapes)),
        backward_(std::move(backward)),
        needs_grad_(std::make_unique<bool[]>(next_functions().size())) {
    for (std::size_t i = 0; i < next_functions().size(); ++i) {
      needs_grad_[i] = next_functions()[i] != nullptr;
    }
  }

  void Release() override { backward_ = nullptr; }

 protected:
  std::vector<Tensor> Backward(const Tensor& grad) override {
    RML_CHECK(backward_ != nullptr,
              "the graph through " + name() +
                  " has been freed by an earlier Backward(); pass retain_graph = true to "
                  "backpropagate through it twice");
    return backward_(grad, std::span<const bool>(needs_grad_.get(), next_functions().size()));
  }

 private:
  BackwardFn backward_;
  std::unique_ptr<bool[]> needs_grad_;
};

class AccumulateGrad final : public Node {
 public:
  explicit AccumulateGrad(std::shared_ptr<VariableImpl> leaf)
      : Node("AccumulateGrad", {}, {}), leaf_(std::move(leaf)) {}

 protected:
  std::vector<Tensor> Backward(const Tensor& grad) override {
    Tensor g = grad;
    for (const Hook& hook : leaf_->hooks) {
      Tensor replaced = hook(g);
      if (replaced.defined()) g = std::move(replaced);
    }
    AccumulateInto(leaf_->grad, g);
    return {};
  }

 private:
  std::shared_ptr<VariableImpl> leaf_;
};

void RunBackward(const std::shared_ptr<Node>& root, const Tensor& seed, bool retain_graph) {
  // Count, for every Node, how many edges lead into it, so a Node runs only
  // once all of its output's gradient contributions have arrived.
  std::unordered_map<Node*, int> dependencies;
  std::vector<Node*> order = {root.get()};
  std::unordered_set<Node*> seen = {root.get()};
  for (std::size_t i = 0; i < order.size(); ++i) {
    for (const std::shared_ptr<Node>& next : order[i]->next_functions()) {
      if (next == nullptr) continue;
      ++dependencies[next.get()];
      if (seen.insert(next.get()).second) order.push_back(next.get());
    }
  }

  std::unordered_map<Node*, Tensor> pending = {{root.get(), seed}};
  std::vector<Node*> ready = {root.get()};
  while (!ready.empty()) {
    Node* node = ready.back();
    ready.pop_back();
    const Tensor grad = std::move(pending[node]);
    pending.erase(node);
    const std::span<const std::shared_ptr<Node>> next = node->next_functions();
    std::vector<Tensor> grads;
    // No gradient arrives when every path into this Node returned none; the
    // Node is skipped, but its inputs' dependency counts still drop.
    if (grad.defined()) {
      grads = node->Apply(grad);
      RML_CHECK(grads.size() == next.size(), node->name() + " returned " +
                                                 std::to_string(grads.size()) + " gradients for " +
                                                 std::to_string(next.size()) + " inputs");
    }
    for (std::size_t i = 0; i < next.size(); ++i) {
      Node* input = next[i].get();
      if (input == nullptr) continue;
      if (!grads.empty() && grads[i].defined()) {
        const Shape& expected = node->input_shapes()[i];
        RML_CHECK(grads[i].shape() == expected && grads[i].dtype() == DType::kF32,
                  node->name() + " returned a gradient of shape " + grads[i].shape().ToString() +
                      " for input " + std::to_string(i) + " of shape " + expected.ToString());
        Tensor& slot = pending[input];
        slot = slot.defined() ? rml::Add(slot, grads[i]) : grads[i];
      }
      if (--dependencies[input] == 0) ready.push_back(input);
    }
  }

  if (!retain_graph) {
    for (Node* node : order) node->Release();
  }
}

}  // namespace

// --- Node ---

Node::Node(std::string name, std::vector<std::shared_ptr<Node>> next,
           std::vector<Shape> input_shapes)
    : name_(std::move(name)), next_(std::move(next)), input_shapes_(std::move(input_shapes)) {}

std::vector<Tensor> Node::Apply(const Tensor& grad) {
  Tensor g = grad;
  for (const Hook& hook : pre_hooks_) {
    Tensor replaced = hook(g);
    if (replaced.defined()) g = std::move(replaced);
  }
  return Backward(g);
}

// --- Variable ---

Variable::Variable(Tensor value, bool requires_grad) : impl_(std::make_shared<VariableImpl>()) {
  RML_CHECK(value.defined(), "Variable needs a defined tensor");
  impl_->value = std::move(value);
  set_requires_grad(requires_grad);
}

const Tensor& Variable::value() const {
  RML_CHECK(defined(), "use of an undefined Variable");
  return impl_->value;
}

bool Variable::requires_grad() const {
  return defined() && (impl_->grad_fn != nullptr || impl_->requires_grad);
}

void Variable::set_requires_grad(bool requires_grad) {
  RML_CHECK(is_leaf(), "set_requires_grad on a non-leaf Variable");
  RML_CHECK(!requires_grad || value().dtype() == DType::kF32,
            "only f32 Variables can require grad");
  impl_->requires_grad = requires_grad;
}

bool Variable::is_leaf() const { return defined() && impl_->grad_fn == nullptr; }

const std::shared_ptr<Node>& Variable::grad_fn() const {
  RML_CHECK(defined(), "use of an undefined Variable");
  return impl_->grad_fn;
}

const Tensor& Variable::grad() const {
  RML_CHECK(defined(), "use of an undefined Variable");
  return impl_->grad;
}

void Variable::ZeroGrad() { impl_->grad = Tensor(); }

void Variable::set_grad(Tensor grad) {
  RML_CHECK(!grad.defined() || grad.shape() == shape(),
            "set_grad: gradient shape " + grad.shape().ToString() + " does not match " +
                shape().ToString());
  impl_->grad = std::move(grad);
}

void Variable::Backward(bool retain_graph) const {
  RML_CHECK(numel() == 1, "Backward() without a gradient needs a one-element Variable, got shape " +
                              shape().ToString());
  Backward(Tensor::Full(shape(), 1.0f), retain_graph);
}

void Variable::Backward(const Tensor& grad, bool retain_graph) const {
  RML_CHECK(grad.shape() == shape(), "Backward: gradient shape " + grad.shape().ToString() +
                                         " does not match " + shape().ToString());
  const std::shared_ptr<Node> root = GradientEdge(*this);
  RML_CHECK(root != nullptr, "Backward on a Variable that does not require grad");
  RunBackward(root, grad, retain_graph);
}

Variable Variable::Detach() const { return Variable(value()); }

void Variable::RegisterHook(Hook hook) {
  RML_CHECK(requires_grad(), "RegisterHook on a Variable that does not require grad");
  if (is_leaf()) {
    impl_->hooks.push_back(std::move(hook));
  } else {
    impl_->grad_fn->RegisterPreHook(std::move(hook));
  }
}

void Variable::RetainGrad() {
  RML_CHECK(requires_grad(), "RetainGrad on a Variable that does not require grad");
  if (is_leaf() || impl_->retains_grad) return;
  impl_->retains_grad = true;
  std::weak_ptr<VariableImpl> weak = impl_;
  impl_->grad_fn->RegisterPreHook([weak](const Tensor& grad) {
    if (const std::shared_ptr<VariableImpl> impl = weak.lock()) AccumulateInto(impl->grad, grad);
    return Tensor();
  });
}

// --- Graph construction ---

std::shared_ptr<Node> GradientEdge(const Variable& v) {
  if (!v.requires_grad()) return nullptr;
  VariableImpl& impl = *v.impl_;
  if (impl.grad_fn != nullptr) return impl.grad_fn;
  std::shared_ptr<Node> accumulator = impl.accumulator.lock();
  if (accumulator == nullptr) {
    accumulator = std::make_shared<AccumulateGrad>(v.impl_);
    impl.accumulator = accumulator;
  }
  return accumulator;
}

Variable MakeResult(Tensor value, std::string name, std::span<const Variable> inputs,
                    BackwardFn backward) {
  Variable out(std::move(value));
  if (!IsGradEnabled()) return out;
  std::vector<std::shared_ptr<Node>> next;
  std::vector<Shape> shapes;
  bool any = false;
  for (const Variable& input : inputs) {
    next.push_back(GradientEdge(input));
    shapes.push_back(input.shape());
    any = any || next.back() != nullptr;
  }
  if (!any) return out;
  out.impl_->grad_fn = std::make_shared<FunctionNode>(std::move(name), std::move(next),
                                                      std::move(shapes), std::move(backward));
  return out;
}

// --- Grad mode ---

bool IsGradEnabled() { return grad_enabled; }

NoGradGuard::NoGradGuard() : previous_(grad_enabled) { grad_enabled = false; }

NoGradGuard::~NoGradGuard() { grad_enabled = previous_; }

}  // namespace rml::autograd

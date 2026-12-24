#include "rml/graph/executor.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/buffer_pool.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/fusion.h"
#include "rml/graph/graph.h"
#include "rml/graph/ops.h"
#include "rml/graph/shape_inference.h"

namespace rml::graph {
namespace {

// The constant id when node `n` is a bias-free conv2d whose only reader is the
// next node, an add of a per-channel constant ([O], [O, 1, 1] or [1, O, 1, 1]):
// JAX and TensorFlow export the conv bias that way. The conv then adds the
// bias itself, saving a pass over its output.
int FoldableConvBias(const Graph& graph, const std::map<int, const Tensor*>& constants,
                     std::size_t n, const std::vector<int>& readers,
                     const std::vector<bool>& pinned, const std::vector<bool>& grouped) {
  if (n + 1 >= graph.nodes.size() || grouped[n + 1]) return -1;
  const Node& conv = graph.nodes[n];
  const Node& add = graph.nodes[n + 1];
  if (conv.op != "conv2d" || conv.inputs.size() != 2 || add.op != "add" || add.inputs.size() != 2) {
    return -1;
  }
  const int y = conv.outputs[0];
  const auto yi = static_cast<std::size_t>(y);
  if (readers[yi] != 1 || pinned[yi] || add.inputs[0] == add.inputs[1]) return -1;
  const int bias = add.inputs[0] == y ? add.inputs[1] : add.inputs[1] == y ? add.inputs[0] : -1;
  if (bias < 0 || !constants.contains(bias)) return -1;
  const Tensor& b = *constants.at(bias);
  const Shape& out = graph.values[yi].shape;
  const Shape& sum = graph.values[static_cast<std::size_t>(add.outputs[0])].shape;
  if (b.dtype() != DType::kF32 || sum != out || b.numel() != out[1]) return -1;
  const std::vector<std::int64_t> want = {1, out[1], 1, 1};
  for (int i = 0; i < b.rank(); ++i) {
    if (b.shape()[i] != want[static_cast<std::size_t>(4 - b.rank() + i)]) return -1;
  }
  return bias;
}

}  // namespace

Expected<Executor> Executor::Create(Graph graph, ExecutorOptions options) {
  RML_ASSIGN_OR_RETURN(const std::vector<ValueInfo> types, InferTypes(graph));
  Executor e;
  const std::size_t num_values = graph.values.size();
  // Graph outputs and constants are never released.
  std::vector<int> last_reader(num_values, -1);
  std::vector<bool> pinned(num_values, false);
  for (int id : graph.outputs) pinned[static_cast<std::size_t>(id)] = true;
  std::map<int, const Tensor*> constants;
  for (const auto& [id, tensor] : graph.constants) {
    pinned[static_cast<std::size_t>(id)] = true;
    constants[id] = &tensor;
  }

  std::map<int, const FusedGroup*> group_at;  // First node of a group -> the group.
  std::vector<FusedGroup> groups;
  if (options.fuse) groups = FindFusionGroups(graph, types);
  for (const FusedGroup& g : groups) group_at[g.nodes.front()] = &g;

  PackedWeights packed_weights;
  std::vector<bool> grouped(graph.nodes.size(), false);
  for (const FusedGroup& g : groups) {
    for (int node : g.nodes) grouped[static_cast<std::size_t>(node)] = true;
  }
  std::vector<int> readers(num_values, 0);
  for (const Node& node : graph.nodes) {
    for (int id : node.inputs) ++readers[static_cast<std::size_t>(id)];
  }

  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    const auto step_index = static_cast<int>(e.steps_.size());
    if (const int bias = options.fuse && !grouped[n]
                             ? FoldableConvBias(graph, constants, n, readers, pinned, grouped)
                             : -1;
        bias >= 0) {
      Node conv = graph.nodes[n];
      conv.inputs.push_back(bias);
      conv.outputs = graph.nodes[n + 1].outputs;
      std::vector<ValueInfo> in;
      for (int id : graph.nodes[n].inputs) in.push_back(graph.values[static_cast<std::size_t>(id)]);
      in.push_back({"", DType::kF32, Shape{in[1].shape[0]}});
      // Constant filters are packed once at load time.
      std::vector<const Tensor*> constant_inputs;
      for (int id : conv.inputs) {
        const auto it = constants.find(id);
        constant_inputs.push_back(it == constants.end() ? nullptr : it->second);
      }
      Expected<CompiledOp> op = CompileOp(conv, in, constant_inputs);
      if (!op) return op.status();
      for (int id : conv.inputs) last_reader[static_cast<std::size_t>(id)] = step_index;
      e.steps_.push_back(
          Step{{"conv2d+add", 2}, std::move(op->kernel), conv.inputs, conv.outputs, {}});
      ++n;
      continue;
    }
    if (const auto it = group_at.find(static_cast<int>(n)); it != group_at.end()) {
      const FusedGroup& g = *it->second;
      for (int id : g.inputs) last_reader[static_cast<std::size_t>(id)] = step_index;
      e.steps_.push_back(Step{{g.Label(graph), static_cast<int>(g.nodes.size())},
                              MakeFusedKernel(g),
                              g.inputs,
                              g.outputs,
                              {}});
      n = static_cast<std::size_t>(g.nodes.back());
      continue;
    }
    const Node& node = graph.nodes[n];
    std::vector<ValueInfo> in;
    std::vector<const Tensor*> constant_inputs;
    for (int id : node.inputs) {
      in.push_back(graph.values[static_cast<std::size_t>(id)]);
      last_reader[static_cast<std::size_t>(id)] = step_index;
      const auto it = constants.find(id);
      constant_inputs.push_back(it == constants.end() ? nullptr : it->second);
    }
    Expected<CompiledOp> op = CompileOp(node, in, constant_inputs, &packed_weights);
    if (!op) return op.status();
    e.steps_.push_back(Step{{node.op, 1}, std::move(op->kernel), node.inputs, node.outputs, {}});
  }
  for (std::size_t id = 0; id < num_values; ++id) {
    if (last_reader[id] >= 0 && !pinned[id]) {
      e.steps_[static_cast<std::size_t>(last_reader[id])].release.push_back(static_cast<int>(id));
    }
  }
  e.graph_ = std::move(graph);
  return e;
}

std::vector<Executor::StepInfo> Executor::step_info() const {
  std::vector<StepInfo> info;
  for (const Step& step : steps_) info.push_back(step.info);
  return info;
}

Expected<std::vector<Tensor>> Executor::Run(std::span<const Tensor> inputs) const {
  return RunImpl(inputs, nullptr);
}

Expected<std::vector<Tensor>> Executor::RunProfiled(std::span<const Tensor> inputs,
                                                    std::vector<double>& step_ms) const {
  step_ms.resize(steps_.size(), 0.0);
  return RunImpl(inputs, &step_ms);
}

Expected<std::vector<Tensor>> Executor::RunImpl(std::span<const Tensor> inputs,
                                                std::vector<double>* node_ms) const {
  const ScopedBufferPool scope(pool_);
  if (inputs.size() != graph_.inputs.size()) {
    return InvalidArgumentError("graph takes " + std::to_string(graph_.inputs.size()) +
                                " inputs, got " + std::to_string(inputs.size()));
  }
  std::vector<Tensor> values(graph_.values.size());
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const ValueInfo& info = graph_.values[static_cast<std::size_t>(graph_.inputs[i])];
    if (inputs[i].dtype() != info.dtype || inputs[i].shape() != info.shape) {
      return InvalidArgumentError("input " + info.name + " must be " +
                                  TypeString(info.dtype, info.shape) + ", got " +
                                  TypeString(inputs[i].dtype(), inputs[i].shape()));
    }
    values[static_cast<std::size_t>(graph_.inputs[i])] = inputs[i];
  }
  for (const auto& [id, tensor] : graph_.constants) values[static_cast<std::size_t>(id)] = tensor;

  std::vector<Tensor> args;
  std::vector<Tensor> outs;
  for (std::size_t n = 0; n < steps_.size(); ++n) {
    const Step& step = steps_[n];
    const auto start = std::chrono::steady_clock::now();
    args.clear();
    for (int id : step.inputs) args.push_back(values[static_cast<std::size_t>(id)]);
    outs.assign(step.outputs.size(), Tensor());
    RML_RETURN_IF_ERROR(step.kernel(args, outs));
    for (std::size_t i = 0; i < outs.size(); ++i) {
      values[static_cast<std::size_t>(step.outputs[i])] = std::move(outs[i]);
    }
    for (int id : step.release) values[static_cast<std::size_t>(id)] = Tensor();
    if (node_ms != nullptr) {
      const std::chrono::duration<double, std::milli> took =
          std::chrono::steady_clock::now() - start;
      (*node_ms)[n] += took.count();
    }
  }
  args.clear();

  std::vector<Tensor> outputs;
  for (int id : graph_.outputs)
    outputs.push_back(values[static_cast<std::size_t>(id)].Contiguous());
  return outputs;
}

}  // namespace rml::graph

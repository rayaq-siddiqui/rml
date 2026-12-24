#include "rml/graph/executor.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/buffer_pool.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/core/thread_pool.h"
#include "rml/graph/batch_split.h"
#include "rml/graph/fusion.h"
#include "rml/graph/graph.h"
#include "rml/graph/matmul_fusion.h"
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

constexpr std::int64_t kFewRows = 6;

// Multiply-adds of a graph's matrix products and convolutions, and the mean
// size of a node's output: its work and its footprint.
struct Cost {
  std::int64_t macs = 0;
  std::int64_t mean_output = 0;
};
// For the graph cut into `parts`: a product that leaves each part only a few
// rows counts for an eighth, because it is bound by reading its weight, which
// every part would then do in full.
Cost EstimateCost(const Graph& graph, std::int64_t parts) {
  Cost cost;
  std::int64_t elements = 0;
  for (const Node& node : graph.nodes) {
    const std::int64_t out =
        graph.values[static_cast<std::size_t>(node.outputs[0])].shape.NumElements();
    elements += out;
    if (node.inputs.size() < 2) continue;
    const Shape& a = graph.values[static_cast<std::size_t>(node.inputs[0])].shape;
    const Shape& b = graph.values[static_cast<std::size_t>(node.inputs[1])].shape;
    if (node.op == "matmul" && a.rank() > 0) {
      const std::int64_t depth = a[a.rank() - 1];
      const bool few_rows = a.NumElements() < kFewRows * parts * depth;
      cost.macs += out * depth / (few_rows ? 8 : 1);
    }
    if (node.op == "conv2d" && b.rank() == 4) cost.macs += out * b[1] * b[2] * b[3];
  }
  cost.mean_output = elements / std::max<std::int64_t>(1, std::ssize(graph.nodes));
  return cost;
}

// How many parts to split a batch into: one per thread, then halved again
// while a part's activations overflow its core's L2, but none for a graph too
// small to pay for waking the threads.
std::int64_t PartsFor(const Graph& graph, int threads) {
  constexpr std::int64_t kMinPartMacs = std::int64_t{1} << 20;
  constexpr std::int64_t kMaxMeanOutput = std::int64_t{1} << 17;
  const std::int64_t batch = BatchSize(graph);
  const auto next_divisor = [batch](std::int64_t parts) {
    while (parts < batch && batch % parts != 0) ++parts;
    return std::min(parts, batch);
  };
  std::int64_t parts = next_divisor(threads);
  const Cost cost = EstimateCost(graph, parts);
  if (cost.macs / parts < kMinPartMacs) return 1;
  while (parts < batch && cost.mean_output / parts > kMaxMeanOutput) {
    parts = next_divisor(2 * parts);
  }
  return parts;
}

}  // namespace

Expected<Executor> Executor::Create(Graph graph, ExecutorOptions options) {
  if (options.split_batch) {
    const std::int64_t parts = PartsFor(graph, ThreadPool::Default().num_threads());
    if (std::optional<Graph> part = SplitBatch(graph, parts)) {
      // A graph that loads must fail here if its recorded shapes are wrong,
      // split or not.
      RML_RETURN_IF_ERROR(InferTypes(graph).status());
      RML_ASSIGN_OR_RETURN(Executor compiled, Compile(*std::move(part), options));
      Executor e;
      e.graph_ = std::move(graph);
      e.parts_ = parts;
      e.part_ = std::make_shared<const Executor>(std::move(compiled));
      const std::int64_t lanes = std::min<std::int64_t>(parts, ThreadPool::Default().num_threads());
      for (std::int64_t i = 0; i < lanes; ++i) {
        e.lane_pools_.push_back(std::make_shared<BufferPool>());
      }
      return e;
    }
  }
  return Compile(std::move(graph), options);
}

Expected<Executor> Executor::Compile(Graph graph, const ExecutorOptions& options) {
  RML_ASSIGN_OR_RETURN(std::vector<ValueInfo> types, InferTypes(graph));
  if (options.fuse) HoistViews(&graph);
  Executor e;
  // Graph outputs and constants are never released.
  std::vector<bool> pinned(graph.values.size(), false);
  for (int id : graph.outputs) pinned[static_cast<std::size_t>(id)] = true;
  std::map<int, const Tensor*> constants;
  for (const auto& [id, tensor] : graph.constants) {
    pinned[static_cast<std::size_t>(id)] = true;
    constants[id] = &tensor;
  }

  if (options.fuse) {
    FuseMatMuls(&graph, &types, &pinned);
    // Adding constants may have moved the others.
    for (const auto& [id, tensor] : graph.constants) constants[id] = &tensor;
  }
  const std::size_t num_values = graph.values.size();
  std::vector<int> last_reader(num_values, -1);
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
    if (node.op == kMatMulAdd) {
      for (int id : node.inputs) last_reader[static_cast<std::size_t>(id)] = step_index;
      e.steps_.push_back(
          Step{{node.op, node.attrs.at("nodes").get<int>()},
               MatMulAddKernel(
                   {constants.at(node.attrs.at("weight").get<int>()),
                    node.attrs.at("row").get<bool>(), node.attrs.at("full").get<bool>(),
                    node.attrs.contains("second") ? constants.at(node.attrs.at("second").get<int>())
                                                  : nullptr,
                    types[static_cast<std::size_t>(node.outputs[0])].shape},
                   &packed_weights),
               node.inputs,
               node.outputs,
               {}});
      continue;
    }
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
  if (part_ != nullptr) return part_->step_info();
  std::vector<StepInfo> info;
  for (const Step& step : steps_) info.push_back(step.info);
  return info;
}

Expected<std::vector<Tensor>> Executor::Run(std::span<const Tensor> inputs) const {
  return RunImpl(inputs, nullptr);
}

Expected<std::vector<Tensor>> Executor::RunProfiled(std::span<const Tensor> inputs,
                                                    std::vector<double>& step_ms) const {
  step_ms.resize(step_info().size(), 0.0);
  return RunImpl(inputs, &step_ms);
}

Expected<std::vector<Tensor>> Executor::RunImpl(std::span<const Tensor> inputs,
                                                std::vector<double>* step_ms) const {
  RML_RETURN_IF_ERROR(CheckInputs(inputs));
  const ScopedBufferPool scope(pool_);
  return part_ != nullptr ? RunParts(inputs, step_ms) : RunSteps(inputs, step_ms);
}

Status Executor::CheckInputs(std::span<const Tensor> inputs) const {
  if (inputs.size() != graph_.inputs.size()) {
    return InvalidArgumentError("graph takes " + std::to_string(graph_.inputs.size()) +
                                " inputs, got " + std::to_string(inputs.size()));
  }
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const ValueInfo& info = graph_.values[static_cast<std::size_t>(graph_.inputs[i])];
    if (inputs[i].dtype() != info.dtype || inputs[i].shape() != info.shape) {
      return InvalidArgumentError("input " + info.name + " must be " +
                                  TypeString(info.dtype, info.shape) + ", got " +
                                  TypeString(inputs[i].dtype(), inputs[i].shape()));
    }
  }
  return OkStatus();
}

Expected<std::vector<Tensor>> Executor::RunParts(std::span<const Tensor> inputs,
                                                 std::vector<double>* step_ms) const {
  std::vector<Tensor> outputs;
  for (int id : graph_.outputs) {
    const ValueInfo& info = graph_.values[static_cast<std::size_t>(id)];
    outputs.push_back(Tensor::Empty(info.shape, info.dtype));
  }
  const auto run_part = [&](std::int64_t p) -> Status {
    std::vector<Tensor> in;
    for (const Tensor& x : inputs) {
      const std::int64_t rows = x.dim(0) / parts_;
      in.push_back(x.Slice(0, p * rows, (p + 1) * rows));
    }
    RML_ASSIGN_OR_RETURN(const std::vector<Tensor> out, part_->RunSteps(in, step_ms));
    for (std::size_t i = 0; i < out.size(); ++i) {
      const std::size_t bytes =
          static_cast<std::size_t>(out[i].numel()) * DTypeBlockBytes(out[i].dtype());
      std::memcpy(outputs[i].raw_data() + static_cast<std::size_t>(p) * bytes, out[i].raw_data(),
                  bytes);
    }
    return OkStatus();
  };
  if (step_ms != nullptr) {
    for (std::int64_t p = 0; p < parts_; ++p) RML_RETURN_IF_ERROR(run_part(p));
    return outputs;
  }
  const auto lanes = static_cast<std::int64_t>(lane_pools_.size());
  std::vector<Status> status(lane_pools_.size(), OkStatus());
  std::atomic<std::int64_t> next{0};
  ThreadPool::Default().ParallelFor(0, lanes, 1, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t lane = begin; lane < end; ++lane) {
      const auto l = static_cast<std::size_t>(lane);
      const ScopedBufferPool scope(lane_pools_[l]);
      for (std::int64_t p = next.fetch_add(1); p < parts_; p = next.fetch_add(1)) {
        if (Status s = run_part(p); !s.ok()) status[l] = std::move(s);
      }
    }
  });
  for (Status& s : status) RML_RETURN_IF_ERROR(std::move(s));
  return outputs;
}

Expected<std::vector<Tensor>> Executor::RunSteps(std::span<const Tensor> inputs,
                                                 std::vector<double>* step_ms) const {
  std::vector<Tensor> values(graph_.values.size());
  for (std::size_t i = 0; i < inputs.size(); ++i) {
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
    if (step_ms != nullptr) {
      const std::chrono::duration<double, std::milli> took =
          std::chrono::steady_clock::now() - start;
      (*step_ms)[n] += took.count();
    }
  }
  args.clear();

  std::vector<Tensor> outputs;
  for (int id : graph_.outputs)
    outputs.push_back(values[static_cast<std::size_t>(id)].Contiguous());
  return outputs;
}

}  // namespace rml::graph

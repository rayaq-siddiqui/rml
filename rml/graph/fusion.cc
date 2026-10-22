#include "rml/graph/fusion.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/core/thread_pool.h"
#include "rml/graph/graph.h"
#include "rml/graph/kernels.h"
#include "rml/graph/ops.h"

namespace rml::graph {
namespace {

// Tile width: a program of a few dozen steps keeps every tile buffer in L1.
constexpr std::int64_t kTile = 512;

struct FusibleOp {
  bool unary = true;
  bool copy = false;
  kernels::Unary unary_op = kernels::Unary::kNeg;
  kernels::Binary binary_op = kernels::Binary::kAdd;
};

std::optional<FusibleOp> Classify(const Node& node) {
  static const auto* unary = new std::map<std::string_view, kernels::Unary>{
      {"neg", kernels::Unary::kNeg},   {"abs", kernels::Unary::kAbs},
      {"exp", kernels::Unary::kExp},   {"log", kernels::Unary::kLog},
      {"sqrt", kernels::Unary::kSqrt}, {"rsqrt", kernels::Unary::kRsqrt},
      {"tanh", kernels::Unary::kTanh}, {"sigmoid", kernels::Unary::kSigmoid},
      {"relu", kernels::Unary::kRelu}, {"silu", kernels::Unary::kSilu},
      {"erf", kernels::Unary::kErf},   {"sin", kernels::Unary::kSin},
      {"cos", kernels::Unary::kCos},
  };
  static const auto* binary = new std::map<std::string_view, kernels::Binary>{
      {"add", kernels::Binary::kAdd},     {"sub", kernels::Binary::kSub},
      {"mul", kernels::Binary::kMul},     {"div", kernels::Binary::kDiv},
      {"maximum", kernels::Binary::kMax}, {"minimum", kernels::Binary::kMin},
  };
  FusibleOp op;
  if (const auto it = unary->find(node.op); it != unary->end()) {
    op.unary_op = it->second;
    return op;
  }
  if (const auto it = binary->find(node.op); it != binary->end()) {
    op.unary = false;
    op.binary_op = it->second;
    return op;
  }
  if (node.op == "gelu" && node.attrs.contains("approximate") &&
      node.attrs["approximate"].is_string()) {
    const std::string mode = node.attrs["approximate"].get<std::string>();
    if (mode != "tanh" && mode != "none") return std::nullopt;
    op.unary_op = mode == "tanh" ? kernels::Unary::kGeluTanh : kernels::Unary::kGeluErf;
    return op;
  }
  if (node.op == "pow" && node.attrs.contains("exponent") && node.attrs["exponent"].is_number()) {
    const float e = node.attrs["exponent"].get<float>();
    static const auto* exact =
        new std::map<float, kernels::Unary>{{2.0f, kernels::Unary::kSquare},
                                            {3.0f, kernels::Unary::kCube},
                                            {0.5f, kernels::Unary::kSqrt},
                                            {-0.5f, kernels::Unary::kRsqrt},
                                            {-1.0f, kernels::Unary::kReciprocal}};
    if (e == 1.0f) {
      op.copy = true;
      return op;
    }
    if (const auto it = exact->find(e); it != exact->end()) {
      op.unary_op = it->second;
      return op;
    }
  }
  return std::nullopt;
}

// Whether node n can join a group of shape `shape`: a fusible op on f32 data
// whose inputs all have a layout the tile loops take.
bool Fusible(const Graph& graph, const std::vector<ValueInfo>& types, std::size_t n,
             const Shape& shape) {
  const Node& node = graph.nodes[n];
  if (node.outputs.size() != 1) return false;
  const ValueInfo& out = types[static_cast<std::size_t>(node.outputs[0])];
  if (out.dtype != DType::kF32 || out.shape != shape) return false;
  const std::optional<FusibleOp> op = Classify(node);
  if (!op || node.inputs.size() != (op->unary ? 1u : 2u)) return false;
  for (int id : node.inputs) {
    const ValueInfo& in = types[static_cast<std::size_t>(id)];
    if (in.dtype != DType::kF32) return false;
    if (op->unary && in.shape != shape) return false;
    if (!FastOperandLayout(in.shape, shape)) return false;
  }
  return true;
}

}  // namespace

std::string FusedGroup::Label(const Graph& graph) const {
  std::string label = "fused(";
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (i > 0) label += ",";
    label += graph.nodes[static_cast<std::size_t>(nodes[i])].op;
  }
  return label + ")";
}

std::vector<FusedGroup> FindFusionGroups(const Graph& graph, const std::vector<ValueInfo>& types) {
  std::vector<std::vector<std::size_t>> readers(graph.values.size());
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    for (int id : graph.nodes[n].inputs) readers[static_cast<std::size_t>(id)].push_back(n);
  }
  const std::set<int> graph_outputs(graph.outputs.begin(), graph.outputs.end());

  std::vector<FusedGroup> groups;
  std::size_t i = 0;
  while (i < graph.nodes.size()) {
    const Node& first = graph.nodes[i];
    if (first.outputs.size() != 1) {
      ++i;
      continue;
    }
    const Shape shape = types[static_cast<std::size_t>(first.outputs[0])].shape;
    if (!Fusible(graph, types, i, shape)) {
      ++i;
      continue;
    }
    // Extend over following fusible nodes that read something the group made.
    std::vector<std::size_t> members = {i};
    std::set<int> made = {first.outputs[0]};
    for (std::size_t j = i + 1; j < graph.nodes.size() && Fusible(graph, types, j, shape); ++j) {
      const Node& node = graph.nodes[j];
      if (std::none_of(node.inputs.begin(), node.inputs.end(),
                       [&](int id) { return made.contains(id); })) {
        break;
      }
      members.push_back(j);
      made.insert(node.outputs[0]);
    }
    // The longest prefix whose intermediates are read only inside it.
    std::size_t length = members.size();
    for (; length >= 2; --length) {
      const std::size_t last = members[length - 1];
      bool ok = true;
      for (std::size_t m = 0; m + 1 < length && ok; ++m) {
        const int id = graph.nodes[members[m]].outputs[0];
        ok = !graph_outputs.contains(id);
        for (std::size_t r : readers[static_cast<std::size_t>(id)]) ok = ok && r <= last;
      }
      if (ok) break;
    }
    if (length < 2) {
      ++i;
      continue;
    }

    FusedGroup group;
    group.shape = shape;
    std::map<int, int> step_of;   // Value id -> program step that makes it.
    std::map<int, int> input_of;  // Value id -> index in group.inputs.
    for (std::size_t m = 0; m < length; ++m) {
      const std::size_t n = members[m];
      const Node& node = graph.nodes[n];
      const FusibleOp op = *Classify(node);
      FusedStep step;
      step.unary = op.unary;
      step.copy = op.copy;
      step.unary_op = op.unary_op;
      step.binary_op = op.binary_op;
      std::vector<FusedOperand> operands;
      for (int id : node.inputs) {
        FusedOperand operand;
        if (const auto it = step_of.find(id); it != step_of.end()) {
          operand.kind = FusedOperand::Kind::kStep;
          operand.index = it->second;
        } else {
          auto [it2, inserted] = input_of.emplace(id, static_cast<int>(group.inputs.size()));
          if (inserted) group.inputs.push_back(id);
          operand.kind = FusedOperand::Kind::kInput;
          operand.index = it2->second;
          operand.layout = *FastOperandLayout(types[static_cast<std::size_t>(id)].shape, shape);
        }
        operands.push_back(operand);
      }
      step.a = operands[0];
      if (!op.unary) step.b = operands[1];
      step_of[node.outputs[0]] = static_cast<int>(group.program.size());
      group.program.push_back(step);
      group.nodes.push_back(static_cast<int>(n));
    }
    group.output = graph.nodes[members[length - 1]].outputs[0];
    groups.push_back(std::move(group));
    i = members[length - 1] + 1;
  }
  return groups;
}

Kernel MakeFusedKernel(const FusedGroup& group) {
  const Shape shape = group.shape;
  const std::int64_t numel = shape.NumElements();
  bool flat = true;  // No row or column operands: tile the data as one long row.
  for (const FusedStep& step : group.program) {
    for (const FusedOperand* o : {&step.a, &step.b}) {
      if (o->kind == FusedOperand::Kind::kInput &&
          (o->layout == kernels::Operand::kRow || o->layout == kernels::Operand::kColumn)) {
        flat = false;
      }
    }
  }
  const std::int64_t n = flat ? numel : (shape.rank() == 0 ? 1 : shape[shape.rank() - 1]);
  const std::int64_t rows = n == 0 ? 0 : numel / n;
  const std::vector<FusedStep> program = group.program;
  return [program, shape, rows, n](std::span<const Tensor> in, std::span<Tensor> out) -> Status {
    std::vector<Tensor> inputs;
    std::vector<const float*> data;
    for (const Tensor& t : in) {
      inputs.push_back(t.Contiguous());
      data.push_back(inputs.back().data<float>());
    }
    Tensor y = Tensor::Empty(shape);
    float* yv = y.data<float>();
    const std::int64_t tiles_per_row = (n + kTile - 1) / kTile;
    const std::int64_t steps = static_cast<std::int64_t>(program.size());
    // About 64K element-steps per task, enough to pay for waking the pool.
    const std::int64_t grain = std::max<std::int64_t>(
        1, (std::int64_t{1} << 16) / (kTile * std::max<std::int64_t>(steps, 1)));
    ThreadPool::Default().ParallelFor(
        0, rows * tiles_per_row, grain, [&](std::int64_t begin, std::int64_t end) {
          std::vector<float> buffers(static_cast<std::size_t>(steps * kTile));
          for (std::int64_t t = begin; t < end; ++t) {
            const std::int64_t r = t / tiles_per_row;
            const std::int64_t j0 = (t % tiles_per_row) * kTile;
            const std::int64_t len = std::min(kTile, n - j0);
            const auto operand = [&](const FusedOperand& o, bool& vector) -> const float* {
              if (o.kind == FusedOperand::Kind::kStep) {
                vector = true;
                return buffers.data() + o.index * kTile;
              }
              const float* base = data[static_cast<std::size_t>(o.index)];
              switch (o.layout) {
                case kernels::Operand::kFull:
                  vector = true;
                  return base + r * n + j0;
                case kernels::Operand::kRow:
                  vector = true;
                  return base + j0;
                case kernels::Operand::kColumn:
                  vector = false;
                  return base + r;
                case kernels::Operand::kScalar:
                  vector = false;
                  return base;
              }
              return base;
            };
            for (std::int64_t s = 0; s < steps; ++s) {
              const FusedStep& step = program[static_cast<std::size_t>(s)];
              float* dst = s == steps - 1 ? yv + r * n + j0 : buffers.data() + s * kTile;
              bool a_vector = true;
              const float* a = operand(step.a, a_vector);
              if (step.unary) {
                if (step.copy) {
                  if (a_vector) {
                    std::memmove(dst, a, sizeof(float) * static_cast<std::size_t>(len));
                  } else {
                    std::fill(dst, dst + len, *a);
                  }
                } else {
                  kernels::UnaryTile(step.unary_op, a, dst, len);
                }
              } else {
                bool b_vector = true;
                const float* b = operand(step.b, b_vector);
                kernels::BinaryTile(step.binary_op, a, a_vector, b, b_vector, dst, len);
              }
            }
          }
        });
    out[0] = std::move(y);
    return OkStatus();
  };
}

}  // namespace rml::graph

#include "rml/graph/fusion.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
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

// Enough for a recurrence of a few hundred steps in one program.
constexpr std::size_t kMaxSteps = 1024;

// The shape without leading 1s: [1, 64, 256] and [64, 256] hold the same
// elements in the same order.
Shape Canonical(const Shape& shape) {
  int lead = 0;
  while (lead < shape.rank() && shape[lead] == 1) ++lead;
  return Shape(std::span<const std::int64_t>(shape.dims()).subspan(static_cast<std::size_t>(lead)));
}

// The fused kernel walks rows of the last dimension in row-major order, so
// any two shapes with the same element count and last dimension name the same
// rows: [4160, 768] and [64, 65, 768] fuse into one group.
bool SameRows(const Shape& a, const Shape& b) {
  const std::int64_t last_a = a.rank() == 0 ? 1 : a[a.rank() - 1];
  const std::int64_t last_b = b.rank() == 0 ? 1 : b[b.rank() - 1];
  return a.NumElements() == b.NumElements() && last_a == last_b;
}

bool IsReshape(const Node& node) {
  return node.op == "reshape" || node.op == "squeeze" || node.op == "unsqueeze";
}

// Whether node n can join a group with the rows of `shape`: a fusible op on
// f32 data whose inputs all have a layout the tile loops take. A reshape
// joins only when it reads a value the group made, so a reshape of an outside
// value stays a free view.
bool Fusible(const Graph& graph, const std::vector<ValueInfo>& types, std::size_t n,
             const Shape& shape, const std::set<int>& made) {
  const Node& node = graph.nodes[n];
  if (node.outputs.size() != 1) return false;
  const ValueInfo& out = types[static_cast<std::size_t>(node.outputs[0])];
  if (out.dtype != DType::kF32 || !SameRows(out.shape, shape)) return false;
  if (IsReshape(node)) {
    return !node.inputs.empty() && made.contains(node.inputs[0]) &&
           SameRows(types[static_cast<std::size_t>(node.inputs[0])].shape, shape);
  }
  const Shape out_shape = Canonical(out.shape);
  const std::optional<FusibleOp> op = Classify(node);
  if (!op || node.inputs.size() != (op->unary ? 1u : 2u)) return false;
  for (int id : node.inputs) {
    const ValueInfo& in = types[static_cast<std::size_t>(id)];
    if (in.dtype != DType::kF32) return false;
    const Shape canonical = Canonical(in.shape);
    if (op->unary && canonical != out_shape) return false;
    if (!FastOperandLayout(canonical, out_shape)) return false;
  }
  return true;
}

// Elements between consecutive length-n rows of `t`, when its last axis is
// contiguous and its other axes collapse into one evenly strided row axis.
std::optional<std::int64_t> RowStride(const Tensor& t, std::int64_t n) {
  if (t.IsContiguous()) return n;
  const int rank = t.rank();
  if (rank == 0 || (t.dim(rank - 1) != 1 && t.strides()[rank - 1] != 1)) return std::nullopt;
  std::optional<std::int64_t> row;
  std::int64_t expected = 0;
  for (int i = rank - 2; i >= 0; --i) {
    if (t.dim(i) == 1) continue;
    if (!row) {
      row = t.strides()[i];
      if (*row < n) return std::nullopt;
    } else if (t.strides()[i] != expected) {
      return std::nullopt;
    }
    expected = t.strides()[i] * t.dim(i);
  }
  return row.value_or(n);
}

// The tile buffer each step without an output writes to, and how many there
// are. A buffer is reused once its last reader has run, so that a long program
// stays in L1.
std::pair<std::vector<std::int64_t>, std::int64_t> AssignBuffers(
    const std::vector<FusedStep>& program) {
  std::vector<std::size_t> last_reader(program.size(), 0);
  for (std::size_t s = 0; s < program.size(); ++s) {
    last_reader[s] = s;
    for (const FusedOperand* o : {&program[s].a, &program[s].b}) {
      if (o->kind == FusedOperand::Kind::kStep) last_reader[static_cast<std::size_t>(o->index)] = s;
    }
  }
  std::vector<std::vector<std::int64_t>> released(program.size());
  std::vector<std::int64_t> slots(program.size(), -1);
  std::vector<std::int64_t> free;
  std::int64_t count = 0;
  for (std::size_t s = 0; s < program.size(); ++s) {
    if (program[s].output < 0) {
      if (free.empty()) free.push_back(count++);
      slots[s] = free.back();
      free.pop_back();
      released[last_reader[s]].push_back(slots[s]);
    }
    free.insert(free.end(), released[s].begin(), released[s].end());
  }
  return {std::move(slots), count};
}

// If the node after the group joins results that nothing else reads, row by row,
// makes it part of the group.
void AbsorbConcat(const Graph& graph, const std::vector<ValueInfo>& types,
                  const std::vector<std::vector<std::size_t>>& readers,
                  const std::set<int>& graph_outputs, FusedGroup* group) {
  const auto next = static_cast<std::size_t>(group->nodes.back()) + 1;
  if (next >= graph.nodes.size() || graph.nodes[next].op != "concat") return;
  const Node& concat = graph.nodes[next];
  const auto axis_attr = concat.attrs.find("axis");
  if (axis_attr == concat.attrs.end() || !axis_attr->is_number_integer()) return;
  const Shape& out = types[static_cast<std::size_t>(concat.outputs[0])].shape;
  std::int64_t axis = axis_attr->get<std::int64_t>();
  if (axis < 0) axis += out.rank();
  std::int64_t rows = 1;
  for (int i = 0; i < axis; ++i) rows *= out[i];
  const std::int64_t last = group->shape.rank() == 0 ? 1 : group->shape[group->shape.rank() - 1];
  if (group->shape.NumElements() == 0 || rows * last != group->shape.NumElements()) return;

  // Every result must go to the concat and nowhere else.
  std::map<int, std::int64_t> offset_of;
  for (std::size_t i = 0; i < concat.inputs.size(); ++i) {
    offset_of[concat.inputs[i]] = static_cast<std::int64_t>(i) * last;
  }
  if (offset_of.size() != concat.inputs.size() || offset_of.size() != group->outputs.size()) return;
  for (const int id : group->outputs) {
    const std::vector<std::size_t>& r = readers[static_cast<std::size_t>(id)];
    const bool only_here =
        std::none_of(r.begin(), r.end(), [&](std::size_t n) { return n > next; });
    if (!offset_of.contains(id) || !only_here || graph_outputs.contains(id)) return;
  }
  const std::int64_t row_stride = static_cast<std::int64_t>(concat.inputs.size()) * last;
  for (std::size_t o = 0; o < group->outputs.size(); ++o) {
    group->targets[o] = {0, offset_of.at(group->outputs[o]), row_stride};
  }
  group->outputs = {concat.outputs[0]};
  group->output_shapes = {out};
  group->nodes.push_back(static_cast<int>(next));
}

}  // namespace

std::string FusedGroup::Label(const Graph& graph) const {
  constexpr std::size_t kNamed = 12;
  std::string label = "fused(";
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (i == kNamed) return label + ",... " + std::to_string(nodes.size()) + " ops)";
    if (i > 0) label += ",";
    label += graph.nodes[static_cast<std::size_t>(nodes[i])].op;
  }
  return label + ")";
}

void HoistViews(Graph* graph) {
  const std::vector<Node>& nodes = graph->nodes;
  const auto is_view = [](const Node& node) {
    return node.op == "slice" || node.op == "squeeze" || node.op == "unsqueeze";
  };
  std::vector<std::vector<std::size_t>> views(graph->values.size());  // Of each value.
  std::vector<bool> made(graph->values.size(), false);                // By a node.
  for (std::size_t n = 0; n < nodes.size(); ++n) {
    if (is_view(nodes[n])) views[static_cast<std::size_t>(nodes[n].inputs[0])].push_back(n);
    for (int id : nodes[n].outputs) made[static_cast<std::size_t>(id)] = true;
  }
  std::vector<std::size_t> order;
  // Appends the views of the values made at order[from] and later.
  const auto append_views = [&](std::size_t from) {
    for (std::size_t i = from; i < order.size(); ++i) {
      for (int id : nodes[order[i]].outputs) {
        const std::vector<std::size_t>& v = views[static_cast<std::size_t>(id)];
        order.insert(order.end(), v.begin(), v.end());
      }
    }
  };
  for (std::size_t id = 0; id < views.size(); ++id) {
    if (!made[id]) order.insert(order.end(), views[id].begin(), views[id].end());
  }
  append_views(0);
  for (std::size_t n = 0; n < nodes.size(); ++n) {
    if (is_view(nodes[n])) continue;
    order.push_back(n);
    append_views(order.size() - 1);
  }
  std::vector<Node> sorted;
  sorted.reserve(nodes.size());
  for (const std::size_t n : order) sorted.push_back(std::move(graph->nodes[n]));
  graph->nodes = std::move(sorted);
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
    const Shape shape = Canonical(types[static_cast<std::size_t>(first.outputs[0])].shape);
    std::set<int> made;
    if (!Fusible(graph, types, i, shape, made)) {
      ++i;
      continue;
    }
    // Every following fusible node of the same shape, connected or not.
    std::vector<std::size_t> members = {i};
    made.insert(first.outputs[0]);
    for (std::size_t j = i + 1; j < graph.nodes.size() && members.size() < kMaxSteps &&
                                Fusible(graph, types, j, shape, made);
         ++j) {
      members.push_back(j);
      made.insert(graph.nodes[j].outputs[0]);
    }
    // Trailing reshapes would only copy what the step before them wrote.
    while (members.size() > 1 && IsReshape(graph.nodes[members.back()])) members.pop_back();
    if (members.size() < 2) {
      ++i;
      continue;
    }
    const std::size_t last = members.back();

    FusedGroup group;
    group.shape = shape;
    std::map<int, int> step_of;   // Value id -> program step that makes it.
    std::map<int, int> input_of;  // Value id -> index in group.inputs.
    for (const std::size_t n : members) {
      const Node& node = graph.nodes[n];
      FusedStep step;
      std::vector<int> operand_ids = node.inputs;
      if (IsReshape(node)) {
        step.copy = true;
        operand_ids.resize(1);
      } else {
        const FusibleOp op = *Classify(node);
        step.unary = op.unary;
        step.copy = op.copy;
        step.unary_op = op.unary_op;
        step.binary_op = op.binary_op;
      }
      std::vector<FusedOperand> operands;
      for (int id : operand_ids) {
        FusedOperand operand;
        if (const auto it = step_of.find(id); it != step_of.end()) {
          operand.kind = FusedOperand::Kind::kStep;
          operand.index = it->second;
        } else {
          auto [it2, inserted] = input_of.emplace(id, static_cast<int>(group.inputs.size()));
          if (inserted) group.inputs.push_back(id);
          operand.kind = FusedOperand::Kind::kInput;
          operand.index = it2->second;
          operand.layout =
              *FastOperandLayout(Canonical(types[static_cast<std::size_t>(id)].shape),
                                 Canonical(types[static_cast<std::size_t>(node.outputs[0])].shape));
        }
        operands.push_back(operand);
      }
      step.a = operands[0];
      if (!step.unary) step.b = operands[1];
      const int id = node.outputs[0];
      const std::vector<std::size_t>& r = readers[static_cast<std::size_t>(id)];
      if (n == last || graph_outputs.contains(id) || r.empty() ||
          std::any_of(r.begin(), r.end(), [&](std::size_t reader) { return reader > last; })) {
        step.output = static_cast<int>(group.targets.size());
        group.targets.push_back({static_cast<int>(group.outputs.size()), 0, 0});
        group.outputs.push_back(id);
        group.output_shapes.push_back(types[static_cast<std::size_t>(id)].shape);
      }
      step_of[id] = static_cast<int>(group.program.size());
      group.program.push_back(step);
      group.nodes.push_back(static_cast<int>(n));
    }
    AbsorbConcat(graph, types, readers, graph_outputs, &group);
    i = static_cast<std::size_t>(group.nodes.back()) + 1;
    groups.push_back(std::move(group));
  }
  return groups;
}

Kernel MakeFusedKernel(const FusedGroup& group) {
  const Shape shape = group.shape;
  const std::int64_t numel = shape.NumElements();
  bool broadcast = false;  // Whether tiles must stay within the real rows.
  for (const FusedStep& step : group.program) {
    for (const FusedOperand* o : {&step.a, &step.b}) {
      if (o->kind == FusedOperand::Kind::kInput &&
          (o->layout == kernels::Operand::kRow || o->layout == kernels::Operand::kColumn)) {
        broadcast = true;
      }
    }
  }
  const std::int64_t last = shape.rank() == 0 ? 1 : shape[shape.rank() - 1];
  std::vector<kernels::Operand> layouts(group.inputs.size(), kernels::Operand::kFull);
  for (const FusedStep& step : group.program) {
    for (const FusedOperand* o : {&step.a, &step.b}) {
      if (o->kind == FusedOperand::Kind::kInput) {
        layouts[static_cast<std::size_t>(o->index)] = o->layout;
      }
    }
  }
  const std::vector<FusedStep> program = group.program;
  const std::vector<Shape> output_shapes = group.output_shapes;
  const auto [slots, num_slots] = AssignBuffers(program);
  const std::vector<FusedTarget> targets = group.targets;
  // Rows that are not adjacent in an output set the tiling too.
  for (const FusedTarget& target : targets) broadcast = broadcast || target.row_stride != 0;
  return [program, targets, output_shapes, layouts, numel, last, broadcast, slots = slots,
          num_slots = num_slots](std::span<const Tensor> in, std::span<Tensor> out) -> Status {
    // Full-size inputs that are row-strided views are read in place; their
    // rows then set the tiling, as row and column operands do.
    std::vector<Tensor> inputs;
    std::vector<std::optional<std::int64_t>> strides;
    bool flat = !broadcast;
    for (std::size_t i = 0; i < in.size(); ++i) {
      std::optional<std::int64_t> stride;
      if (layouts[i] == kernels::Operand::kFull) stride = RowStride(in[i], last);
      inputs.push_back(stride ? in[i] : in[i].Contiguous());
      if (stride && *stride != last) flat = false;
      strides.push_back(stride);
    }
    const std::int64_t n = flat ? numel : last;
    const std::int64_t rows = n == 0 ? 0 : numel / n;
    std::vector<const float*> data;
    std::vector<std::int64_t> row_stride;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      data.push_back(inputs[i].data<float>());
      row_stride.push_back(strides[i] && !flat ? *strides[i] : n);
    }
    std::vector<float*> outputs;
    for (std::size_t o = 0; o < output_shapes.size(); ++o) {
      out[o] = Tensor::Empty(output_shapes[o]);
    }
    std::vector<std::int64_t> output_stride;
    for (const FusedTarget& target : targets) {
      outputs.push_back(out[static_cast<std::size_t>(target.output)].data<float>() + target.offset);
      output_stride.push_back(target.row_stride != 0 ? target.row_stride : n);
    }
    const std::int64_t tiles_per_row = (n + kTile - 1) / kTile;
    const std::int64_t steps = static_cast<std::int64_t>(program.size());
    // About 64K element-steps per task, enough to pay for waking the pool.
    const std::int64_t grain = std::max<std::int64_t>(
        1, (std::int64_t{1} << 16) / (kTile * std::max<std::int64_t>(steps, 1)));
    ThreadPool::Default().ParallelFor(
        0, rows * tiles_per_row, grain, [&](std::int64_t begin, std::int64_t end) {
          std::vector<float> buffers(static_cast<std::size_t>(num_slots * kTile));
          std::vector<const float*> made(static_cast<std::size_t>(steps));
          for (std::int64_t t = begin; t < end; ++t) {
            const std::int64_t r = t / tiles_per_row;
            const std::int64_t j0 = (t % tiles_per_row) * kTile;
            const std::int64_t len = std::min(kTile, n - j0);
            const auto operand = [&](const FusedOperand& o, bool& vector) -> const float* {
              if (o.kind == FusedOperand::Kind::kStep) {
                vector = true;
                return made[static_cast<std::size_t>(o.index)];
              }
              const auto i = static_cast<std::size_t>(o.index);
              const float* base = data[i];
              switch (o.layout) {
                case kernels::Operand::kFull:
                  vector = true;
                  return base + r * row_stride[i] + j0;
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
              const auto target = static_cast<std::size_t>(step.output);
              float* dst = step.output >= 0
                               ? outputs[target] + r * output_stride[target] + j0
                               : buffers.data() + slots[static_cast<std::size_t>(s)] * kTile;
              made[static_cast<std::size_t>(s)] = dst;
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
    return OkStatus();
  };
}

}  // namespace rml::graph

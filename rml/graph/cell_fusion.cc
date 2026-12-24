#include "rml/graph/cell_fusion.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/core/thread_pool.h"
#include "rml/graph/fusion.h"
#include "rml/graph/graph.h"
#include "rml/graph/kernels.h"
#include "rml/graph/matmul_fusion.h"
#include "rml/graph/ops.h"
#include "rml/linalg/gemm.h"

namespace rml::graph {
namespace {

constexpr std::int64_t kUnit = linalg::kColumnUnit;

// The first column of a slice along the last axis of `width`, or -1.
std::int64_t FirstColumn(const Node& slice, const Shape& in) {
  if (slice.op != "slice" || !slice.attrs.contains("axes")) return -1;
  const Json& axes = slice.attrs.at("axes");
  if (axes.size() != 1 || slice.attrs.at("steps")[0].get<std::int64_t>() != 1) return -1;
  const auto axis = axes[0].get<std::int64_t>();
  if (axis != -1 && axis != in.rank() - 1) return -1;
  const auto start = slice.attrs.at("starts")[0].get<std::int64_t>();
  return start < 0 ? start + in[in.rank() - 1] : start;
}

}  // namespace

std::vector<Cell> FindCells(const Graph& graph, const std::vector<ValueInfo>& types,
                            const std::vector<bool>& pinned,
                            const std::vector<FusedGroup>& groups) {
  std::vector<std::vector<std::size_t>> readers(graph.values.size());
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    for (int id : graph.nodes[n].inputs) readers[static_cast<std::size_t>(id)].push_back(n);
  }
  std::vector<Cell> cells;
  std::vector<bool> taken(groups.size(), false);
  for (std::size_t p = 0; p < graph.nodes.size(); ++p) {
    const Node& product = graph.nodes[p];
    if (product.op != kMatMulAdd) continue;
    const auto u = static_cast<std::size_t>(product.outputs[0]);
    const Shape& shape = types[u].shape;
    if (pinned[u] || readers[u].empty()) continue;
    Cell cell;
    cell.product = p;
    std::vector<std::pair<int, std::int64_t>> gates;  // Slice value, first column.
    const bool sliced = std::any_of(readers[u].begin(), readers[u].end(),
                                    [&](std::size_t n) { return graph.nodes[n].op == "slice"; });
    if (sliced) {
      for (const std::size_t n : readers[u]) {
        const std::int64_t first = FirstColumn(graph.nodes[n], shape);
        if (first < 0 || first % kUnit != 0) break;
        cell.slices.push_back(n);
        gates.emplace_back(graph.nodes[n].outputs[0], first);
      }
      if (gates.size() != readers[u].size()) continue;
    } else {
      gates.emplace_back(product.outputs[0], 0);  // The group reads the product itself.
    }

    // The one group that reads every gate, and nothing else does.
    const std::size_t reader = readers[static_cast<std::size_t>(gates[0].first)].empty()
                                   ? graph.nodes.size()
                                   : readers[static_cast<std::size_t>(gates[0].first)][0];
    const auto g = std::find_if(groups.begin(), groups.end(), [&](const FusedGroup& group) {
      return std::find(group.nodes.begin(), group.nodes.end(), static_cast<int>(reader)) !=
             group.nodes.end();
    });
    if (g == groups.end() || taken[static_cast<std::size_t>(g - groups.begin())]) continue;
    const Shape& out = g->shape;
    const std::int64_t units = out.rank() == 0 ? 0 : out[out.rank() - 1];
    const std::int64_t width = shape[shape.rank() - 1];
    if (units == 0 || units % kUnit != 0 ||
        out.NumElements() / units != shape.NumElements() / width) {
      continue;
    }
    const std::vector<kernels::Operand> layouts = FusedProgram(*g).layouts();
    bool fits = true;
    for (const auto& [gate, first] : gates) {
      const auto v = static_cast<std::size_t>(gate);
      const auto input = std::find(g->inputs.begin(), g->inputs.end(), gate);
      fits =
          fits && !pinned[v] && input != g->inputs.end() &&
          layouts[static_cast<std::size_t>(input - g->inputs.begin())] == kernels::Operand::kFull &&
          std::all_of(readers[v].begin(), readers[v].end(), [&](std::size_t n) {
            return std::find(g->nodes.begin(), g->nodes.end(), static_cast<int>(n)) !=
                   g->nodes.end();
          });
      if (fits) cell.first_columns[static_cast<std::size_t>(input - g->inputs.begin())] = first;
    }
    if (!fits) continue;
    taken[static_cast<std::size_t>(g - groups.begin())] = true;
    cell.group = &*g;
    cell.inputs = product.inputs;
    for (std::size_t i = 0; i < g->inputs.size(); ++i) {
      if (!cell.first_columns.contains(i)) cell.inputs.push_back(g->inputs[i]);
    }
    cells.push_back(std::move(cell));
  }
  return cells;
}

Kernel MakeCellKernel(const Cell& cell, const MatMulAdd& product, PackedWeights* packed) {
  std::vector<std::shared_ptr<const linalg::PackedB>> weights = {
      PackWeight(*product.weight, packed)};
  if (product.second != nullptr) weights.push_back(PackWeight(*product.second, packed));
  const Shape& shape = cell.group->shape;
  const std::int64_t units = shape[shape.rank() - 1];
  const std::int64_t rows = shape.NumElements() / units;
  std::int64_t macs = 0;
  for (const auto& weight : weights) macs += rows * weight->view().rows * weight->view().cols;
  return [weights = std::move(weights), program = FusedProgram(*cell.group),
          first_columns = cell.first_columns, output_shapes = cell.group->output_shapes,
          row = product.row, full = product.full, units, rows,
          macs](std::span<const Tensor> in, std::span<Tensor> out) -> Status {
    const std::size_t product_inputs = weights.size() + (row ? 1 : 0) + (full ? 1 : 0);
    const std::int64_t width = weights[0]->view().cols;
    std::vector<Tensor> held;  // Keeps contiguous copies alive.
    held.reserve(in.size());
    const auto dense = [&held](const Tensor& t) {
      held.push_back(t.Contiguous());
      return held.back().data<float>();
    };
    std::vector<linalg::GemmTerm> terms;
    for (std::size_t w = 0; w < weights.size(); ++w) {
      const std::int64_t k = weights[w]->view().rows;
      terms.push_back({linalg::RowMajor(dense(in[w == 0 ? 0 : product_inputs - 1]), rows, k, k),
                       weights[w].get()});
    }
    linalg::GemmAddends addends;
    if (row) addends.row = dense(in[1]);
    if (full) {
      addends.full = dense(in[row ? 2 : 1]);
      addends.full_stride = width;
    }

    FusedProgram::Window whole;
    std::size_t next = product_inputs;
    for (std::size_t i = 0; i < program.layouts().size(); ++i) {
      if (first_columns.contains(i)) {
        whole.inputs.push_back(nullptr);
        whole.input_strides.push_back(0);
        continue;
      }
      const Tensor& t = in[next++];
      switch (program.layouts()[i]) {
        case kernels::Operand::kFull: {
          const std::optional<std::int64_t> stride = RowStride(t, units);
          whole.inputs.push_back(stride ? t.data<float>() : dense(t));
          whole.input_strides.push_back(stride.value_or(units));
          break;
        }
        case kernels::Operand::kColumn:
          whole.inputs.push_back(dense(t));
          whole.input_strides.push_back(1);
          break;
        default:
          whole.inputs.push_back(dense(t));
          whole.input_strides.push_back(0);
      }
    }
    for (std::size_t o = 0; o < output_shapes.size(); ++o) {
      out[o] = Tensor::Empty(output_shapes[o]);
    }
    for (const FusedTarget& target : program.targets()) {
      whole.outputs.push_back(out[static_cast<std::size_t>(target.output)].data<float>() +
                              target.offset);
      whole.output_strides.push_back(target.row_stride != 0 ? target.row_stride : units);
    }

    // One range of units per thread, unless the work would not pay for waking
    // them, and few enough rows at a time for the gates to stay in L2.
    constexpr std::int64_t kMinTaskMacs = std::int64_t{1} << 16;
    constexpr std::int64_t kMaxRows = 96;
    ThreadPool& pool = ThreadPool::Default();
    const std::int64_t tasks =
        std::clamp<std::int64_t>(macs / kMinTaskMacs, 1, pool.available_threads());
    const std::int64_t range =
        std::min(FusedProgram::kTile, (units / kUnit + tasks - 1) / tasks * kUnit);
    const std::int64_t ranges = (units + range - 1) / range;
    const std::int64_t blocks = (rows + kMaxRows - 1) / kMaxRows;
    // Pinned: a range's share of the weight and of the cell's state stay in the
    // cache of the core that used them last.
    const std::int64_t lanes = std::min(tasks, ranges * blocks);
    pool.ParallelForPinned(lanes, [&](std::int64_t lane) {
      thread_local std::vector<float> gates;
      thread_local FusedProgram::Scratch scratch;
      for (std::int64_t t = lane; t < ranges * blocks; t += lanes) {
        const std::int64_t j0 = t % ranges * range, len = std::min(range, units - j0);
        const std::int64_t r0 = t / ranges * kMaxRows, m = std::min(kMaxRows, rows - r0);
        const std::size_t gate_size = static_cast<std::size_t>(m * len);
        gates.resize(std::max(gates.size(), gate_size * first_columns.size()));
        FusedProgram::Window window = whole;
        for (std::size_t i = 0; i < window.inputs.size(); ++i) {
          const kernels::Operand layout = program.layouts()[i];
          if (window.inputs[i] == nullptr) continue;
          window.inputs[i] += r0 * window.input_strides[i];
          if (layout == kernels::Operand::kFull || layout == kernels::Operand::kRow) {
            window.inputs[i] += j0;
          }
        }
        for (std::size_t o = 0; o < window.outputs.size(); ++o) {
          window.outputs[o] += r0 * window.output_strides[o] + j0;
        }
        std::vector<linalg::GemmTerm> block = terms;
        for (linalg::GemmTerm& term : block) {
          term.a.data += r0 * term.a.row_stride;
          term.a.rows = m;
        }
        float* gate = gates.data();
        for (const auto& [input, first] : first_columns) {
          linalg::GemmAddends at = addends;
          if (at.row != nullptr) at.row += first + j0;
          if (at.full != nullptr) at.full += r0 * at.full_stride + first + j0;
          linalg::GemmPackedBColumns(block, first + j0, len, gate, len, at);
          window.inputs[input] = gate;
          window.input_strides[input] = len;
          gate += gate_size;
        }
        for (std::int64_t r = 0; r < m; ++r) program.RunTile(window, r, 0, len, &scratch);
      }
    });
    return OkStatus();
  };
}

}  // namespace rml::graph

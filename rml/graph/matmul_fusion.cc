#include "rml/graph/matmul_fusion.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/graph/graph.h"
#include "rml/graph/ops.h"

namespace rml::graph {
namespace {

using Constants = std::map<int, const Tensor*>;

// Folds the adds that follow a matmul by a packed constant weight into it: a
// bias [n] and a summand of the result's own rows, with reshapes that keep the
// rows in between. Each would otherwise be another pass over the product.
void FoldMatMulAdds(Graph* graph, const std::vector<ValueInfo>& types, const Constants& constants,
                    const std::vector<bool>& pinned) {
  std::vector<int> readers(graph->values.size(), 0);
  for (const Node& node : graph->nodes) {
    for (int id : node.inputs) ++readers[static_cast<std::size_t>(id)];
  }
  const auto type = [&](int id) -> const ValueInfo& { return types[static_cast<std::size_t>(id)]; };
  std::vector<Node> nodes;
  for (std::size_t n = 0; n < graph->nodes.size(); ++n) {
    Node& node = graph->nodes[n];
    if (node.op != "matmul" || !constants.contains(node.inputs[1]) ||
        !PacksWeight(type(node.inputs[0]).shape, *constants.at(node.inputs[1]))) {
      nodes.push_back(std::move(node));
      continue;
    }
    const Shape& product = type(node.outputs[0]).shape;
    const std::int64_t width = product[product.rank() - 1];
    int row = -1, full = -1;
    int value = node.outputs[0];  // The product with the adds so far.
    std::size_t last = n;         // The last add folded.
    int result = value;
    for (std::size_t m = n + 1; m < graph->nodes.size(); ++m) {
      const Node& next = graph->nodes[m];
      const auto v = static_cast<std::size_t>(value);
      if (readers[v] != 1 || pinned[v] || next.outputs.size() != 1) break;
      const Shape& shape = type(next.outputs[0]).shape;
      if (shape.rank() == 0 || shape[shape.rank() - 1] != width ||
          shape.NumElements() != product.NumElements()) {
        break;
      }
      if (next.op == "reshape" && next.inputs[0] == value) {
        value = next.outputs[0];
        continue;
      }
      if (next.op != "add" || (next.inputs[0] != value && next.inputs[1] != value)) break;
      const int other = next.inputs[0] == value ? next.inputs[1] : next.inputs[0];
      const Shape& addend = type(other).shape;
      if (type(other).dtype != DType::kF32 || addend.rank() == 0 ||
          addend[addend.rank() - 1] != width) {
        break;
      }
      if (addend.NumElements() == width && row < 0) {
        row = other;
      } else if (addend.NumElements() == product.NumElements() && full < 0) {
        full = other;
      } else {
        break;
      }
      value = result = next.outputs[0];
      last = m;
    }
    if (last == n) {
      nodes.push_back(std::move(node));
      continue;
    }
    Node folded;
    folded.op = kMatMulAdd;
    folded.inputs = {node.inputs[0]};
    if (row >= 0) folded.inputs.push_back(row);
    if (full >= 0) folded.inputs.push_back(full);
    folded.outputs = {result};
    folded.attrs = {{"weight", node.inputs[1]},
                    {"row", row >= 0},
                    {"full", full >= 0},
                    {"nodes", last - n + 1}};
    nodes.push_back(std::move(folded));
    n = last;
  }
  graph->nodes = std::move(nodes);
}

// A recurrent layer's exporters project the whole input sequence at once, U =
// X W + b, and each step adds its slice of U to the product with the state.
// When U outgrows a core's L2 cache and is only read in disjoint slices, most of them by such
// steps, computes each step's share within the step instead, from the same slice of X, and never
// stores U. (A U that fits is cheaper to make in one product.) Any other slice gets a projection
// of its own. Appends to `types`, `pinned` and the graph's values and constants.
constexpr std::int64_t kSinkElements = std::int64_t{1} << 19;

void SinkProjections(Graph* graph, const Constants& constants, std::vector<ValueInfo>* types,
                     std::vector<bool>* pinned) {
  std::vector<std::vector<std::size_t>> readers(graph->values.size());
  for (std::size_t n = 0; n < graph->nodes.size(); ++n) {
    for (int id : graph->nodes[n].inputs) readers[static_cast<std::size_t>(id)].push_back(n);
  }
  const auto shape = [&](int id) -> const Shape& {
    return (*types)[static_cast<std::size_t>(id)].shape;
  };
  const auto width = [&](int id) { return shape(id)[shape(id).rank() - 1]; };
  const auto add_value = [&](const Shape& s, bool pin) {
    graph->values.push_back({"", DType::kF32, s});
    types->push_back(graph->values.back());
    pinned->push_back(pin);
    return static_cast<int>(types->size()) - 1;
  };
  // Bias pairs summed so far: (step's, projection's) -> the constant.
  std::map<std::pair<int, int>, int> sums;
  std::vector<std::pair<int, Tensor>> added;
  std::vector<bool> dead(graph->nodes.size(), false);
  std::map<std::size_t, Node> after;  // Nodes to insert behind a slice.

  // Whether node `s` is a slice of `u` along other axes than the last.
  const auto cuts_rows = [&](std::size_t s, int u) {
    const Node& slice = graph->nodes[s];
    if (slice.op != "slice" || !slice.attrs.contains("axes")) return false;
    for (const Json& axis : slice.attrs.at("axes")) {
      const auto a = axis.get<std::int64_t>();
      if (a == -1 || a == shape(u).rank() - 1) return false;
    }
    return true;
  };
  struct Step {
    std::size_t node;
    std::vector<std::size_t> views;  // Between the slice and the step.
  };
  // The step that adds the slice `value` to its product, through views.
  const auto find_step = [&](int value, bool has_bias) -> std::optional<Step> {
    Step step{0, {}};
    while (true) {
      const auto v = static_cast<std::size_t>(value);
      if (readers[v].size() != 1 || (*pinned)[v]) return std::nullopt;
      step.node = readers[v][0];
      const Node& reader = graph->nodes[step.node];
      if (reader.op == kMatMulAdd) {
        const bool sinks = reader.attrs.at("full").get<bool>() && reader.inputs.back() == value &&
                           (!has_bias || !reader.attrs.at("row").get<bool>() ||
                            constants.contains(reader.inputs[1]));
        return sinks ? std::optional(step) : std::nullopt;
      }
      const bool view =
          (reader.op == "squeeze" || reader.op == "unsqueeze" || reader.op == "reshape") &&
          reader.inputs[0] == value && shape(reader.outputs[0]).rank() > 0 &&
          width(reader.outputs[0]) == width(value);
      if (!view) return std::nullopt;
      step.views.push_back(step.node);
      value = reader.outputs[0];
    }
  };

  for (std::size_t p = 0; p < graph->nodes.size(); ++p) {
    const Node projection = graph->nodes[p];
    if (projection.op != kMatMulAdd || projection.attrs.at("full").get<bool>() ||
        projection.attrs.contains("second")) {
      continue;
    }
    const int x = projection.inputs[0], u = projection.outputs[0];
    const int bias = projection.attrs.at("row").get<bool>() ? projection.inputs[1] : -1;
    if ((*pinned)[static_cast<std::size_t>(u)] || shape(x).rank() != shape(u).rank() ||
        (bias >= 0 && !constants.contains(bias)) || shape(u).NumElements() <= kSinkElements) {
      continue;
    }
    bool sinks = true;
    for (int i = 0; i + 1 < shape(x).rank(); ++i) sinks = sinks && shape(x)[i] == shape(u)[i];
    const std::vector<std::size_t> slices = readers[static_cast<std::size_t>(u)];
    std::vector<std::optional<Step>> steps;
    std::int64_t elements = 0;
    for (const std::size_t s : slices) {
      sinks = sinks && cuts_rows(s, u);
      if (!sinks) break;
      const int cut = graph->nodes[s].outputs[0];
      elements += shape(cut).NumElements();
      steps.push_back(find_step(cut, bias >= 0));
    }
    const auto found = std::count_if(steps.begin(), steps.end(),
                                     [](const auto& step) { return step.has_value(); });
    // More elements than U has means that slices overlap.
    if (!sinks || 2 * static_cast<std::size_t>(found) <= slices.size() ||
        elements > shape(u).NumElements()) {
      continue;
    }

    for (std::size_t i = 0; i < slices.size(); ++i) {
      const int cut = graph->nodes[slices[i]].outputs[0];
      std::vector<std::int64_t> dims(shape(cut).dims().begin(), shape(cut).dims().end());
      dims.back() = width(x);
      const int part = add_value(Shape(std::span<const std::int64_t>(dims)), false);
      graph->nodes[slices[i]].inputs[0] = x;
      graph->nodes[slices[i]].outputs[0] = part;
      if (!steps[i].has_value()) {
        Node own = projection;
        own.inputs[0] = part;
        own.outputs[0] = cut;
        after.emplace(slices[i], std::move(own));
        continue;
      }
      for (const std::size_t view : steps[i]->views) dead[view] = true;
      Node& step = graph->nodes[steps[i]->node];
      const int own = step.attrs.at("row").get<bool>() ? step.inputs[1] : -1;
      int row = own >= 0 ? own : bias;
      if (own >= 0 && bias >= 0) {
        const auto [it, inserted] = sums.emplace(std::pair(own, bias), 0);
        if (inserted) {
          const Tensor a = constants.at(own)->Contiguous();
          const Tensor b = constants.at(bias)->Contiguous();
          Tensor sum = Tensor::Empty(Shape{width(u)});
          for (std::int64_t j = 0; j < sum.numel(); ++j) {
            sum.data<float>()[j] = a.data<float>()[j] + b.data<float>()[j];
          }
          it->second = add_value(sum.shape(), true);
          added.emplace_back(it->second, std::move(sum));
        }
        row = it->second;
      }
      step.inputs = {step.inputs[0]};
      if (row >= 0) step.inputs.push_back(row);
      step.inputs.push_back(part);
      step.attrs["row"] = row >= 0;
      step.attrs["full"] = false;
      step.attrs["second"] = projection.attrs.at("weight");
    }
    dead[p] = true;
  }

  std::vector<Node> nodes;
  for (std::size_t n = 0; n < graph->nodes.size(); ++n) {
    if (!dead[n]) nodes.push_back(std::move(graph->nodes[n]));
    if (const auto it = after.find(n); it != after.end()) nodes.push_back(std::move(it->second));
  }
  graph->nodes = std::move(nodes);
  for (auto& constant : added) graph->constants.push_back(std::move(constant));
}

}  // namespace

void FuseMatMuls(Graph* graph, std::vector<ValueInfo>* types, std::vector<bool>* pinned) {
  Constants constants;
  for (const auto& [id, tensor] : graph->constants) constants[id] = &tensor;
  FoldMatMulAdds(graph, *types, constants, *pinned);
  SinkProjections(graph, constants, types, pinned);
}

}  // namespace rml::graph

#include "rml/graph/simplify.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "rml/core/shape.h"
#include "rml/graph/graph.h"

namespace rml::graph {
namespace {

struct Range {
  std::int64_t axis, begin, end;
};

// The range of a slice along one axis with step 1; axis -1 for any other node.
Range SliceRange(const Node& node, const Shape& in) {
  const Range none{-1, 0, 0};
  if (node.op != "slice" || !node.attrs.contains("axes") || node.attrs.at("axes").size() != 1 ||
      node.attrs.at("steps")[0].get<std::int64_t>() != 1) {
    return none;
  }
  auto axis = node.attrs.at("axes")[0].get<std::int64_t>();
  if (axis < 0) axis += in.rank();
  if (axis < 0 || axis >= in.rank()) return none;
  const std::int64_t size = in[static_cast<int>(axis)];
  const auto bound = [&](const char* name) {
    const auto at = node.attrs.at(name)[0].get<std::int64_t>();
    return std::clamp<std::int64_t>(at < 0 ? at + size : at, 0, size);
  };
  return {axis, bound("starts"), bound("ends")};
}

void DropUnusedNodes(Graph* graph) {
  std::vector<bool> used(graph->values.size(), false);
  for (int id : graph->outputs) used[static_cast<std::size_t>(id)] = true;
  std::vector<Node> kept;
  for (std::size_t n = graph->nodes.size(); n-- > 0;) {
    Node& node = graph->nodes[n];
    if (std::none_of(node.outputs.begin(), node.outputs.end(),
                     [&](int id) { return used[static_cast<std::size_t>(id)]; })) {
      continue;
    }
    for (int id : node.inputs) used[static_cast<std::size_t>(id)] = true;
    kept.push_back(std::move(node));
  }
  std::reverse(kept.begin(), kept.end());
  graph->nodes = std::move(kept);
}

}  // namespace

void SelectFromConcats(Graph* graph, const std::vector<ValueInfo>& types) {
  const auto shape = [&](int id) -> const Shape& {
    return types[static_cast<std::size_t>(id)].shape;
  };
  std::vector<int> maker(graph->values.size(), -1);
  for (std::size_t n = 0; n < graph->nodes.size(); ++n) {
    for (int id : graph->nodes[n].outputs)
      maker[static_cast<std::size_t>(id)] = static_cast<int>(n);
  }
  const auto made_by = [&](int id) -> const Node* {
    const int n = maker[static_cast<std::size_t>(id)];
    return n < 0 ? nullptr : &graph->nodes[static_cast<std::size_t>(n)];
  };
  for (std::size_t n = 0; n < graph->nodes.size(); ++n) {
    if (graph->nodes[n].inputs.empty()) continue;
    Range range = SliceRange(graph->nodes[n], shape(graph->nodes[n].inputs[0]));
    if (range.axis < 0) continue;
    const Node* source = made_by(graph->nodes[n].inputs[0]);
    Node transpose;
    if (source != nullptr && source->op == "transpose") {
      transpose = *source;
      const auto axis =
          transpose.attrs.at("perm")[static_cast<std::size_t>(range.axis)].get<std::int64_t>();
      range.axis = axis < 0 ? axis + shape(transpose.inputs[0]).rank() : axis;
      source = made_by(transpose.inputs[0]);
    }
    if (source == nullptr || source->op != "concat") continue;
    const Node concat = *source;
    const int rank = shape(concat.outputs[0]).rank();
    auto axis = concat.attrs.at("axis").get<std::int64_t>();
    if (axis < 0) axis += rank;
    if (axis != range.axis) continue;
    std::int64_t begin = 0;
    int part = -1;
    for (int id : concat.inputs) {
      const std::int64_t end = begin + shape(id)[static_cast<int>(axis)];
      if (begin == range.begin && end == range.end) part = id;
      begin = end;
    }
    if (part < 0) continue;
    Node& slice = graph->nodes[n];
    if (transpose.op == "transpose") {
      transpose.inputs[0] = part;
      transpose.outputs = slice.outputs;
      slice = std::move(transpose);
    } else {
      // A slice that keeps everything.
      slice.inputs[0] = part;
      slice.attrs.at("starts")[0] = 0;
      slice.attrs.at("ends")[0] = range.end - range.begin;
    }
  }
  DropUnusedNodes(graph);
}

void StackSideBySide(Graph* graph, std::vector<ValueInfo>* types) {
  std::vector<int> maker(graph->values.size(), -1);
  std::vector<int> readers(graph->values.size(), 0);
  for (int id : graph->outputs) ++readers[static_cast<std::size_t>(id)];
  for (std::size_t n = 0; n < graph->nodes.size(); ++n) {
    for (int id : graph->nodes[n].inputs) ++readers[static_cast<std::size_t>(id)];
    for (int id : graph->nodes[n].outputs) {
      maker[static_cast<std::size_t>(id)] = static_cast<int>(n);
    }
  }
  const auto made_by = [&](int id) -> Node* {
    const int n = maker[static_cast<std::size_t>(id)];
    return n < 0 ? nullptr : &graph->nodes[static_cast<std::size_t>(n)];
  };
  for (Node& transpose : graph->nodes) {
    if (transpose.op != "transpose" || transpose.attrs.at("perm") != Json({1, 0, 2})) continue;
    Node* concat = made_by(transpose.inputs[0]);
    if (concat == nullptr || concat->op != "concat" ||
        readers[static_cast<std::size_t>(transpose.inputs[0])] != 1) {
      continue;
    }
    const auto axis = concat->attrs.at("axis").get<std::int64_t>();
    if (axis != 0 && axis != -3) continue;
    const Shape out = (*types)[static_cast<std::size_t>(transpose.outputs[0])].shape;
    const Shape step{out[0], out[2]};
    std::vector<int> steps;
    for (int id : concat->inputs) {
      const Node* view = made_by(id);
      if (view == nullptr || (view->op != "reshape" && view->op != "unsqueeze") ||
          (*types)[static_cast<std::size_t>(view->inputs[0])].shape != step) {
        break;
      }
      steps.push_back(view->inputs[0]);
    }
    if (steps.size() != concat->inputs.size()) continue;

    const int joined = static_cast<int>(graph->values.size());
    ValueInfo value = (*types)[static_cast<std::size_t>(transpose.outputs[0])];
    value.name += ".joined";
    value.shape = Shape{out[0], out[1] * out[2]};
    graph->values.push_back(value);
    types->push_back(std::move(value));
    concat->inputs = std::move(steps);
    concat->attrs["axis"] = 1;
    concat->outputs = {joined};
    transpose.op = "reshape";
    transpose.inputs = {joined};
    transpose.attrs = {{"shape", {out[0], out[1], out[2]}}};
  }
  DropUnusedNodes(graph);
}

}  // namespace rml::graph

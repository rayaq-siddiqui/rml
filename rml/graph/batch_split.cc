#include "rml/graph/batch_split.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::graph {
namespace {

// The axis a value is split along, or kWhole for one that every part shares.
constexpr int kWhole = -1;

bool IsUnary(std::string_view op) {
  static const std::set<std::string_view> ops = {
      "neg",  "abs", "exp", "log", "sqrt", "rsqrt", "tanh",  "sigmoid", "relu",
      "silu", "erf", "sin", "cos", "gelu", "pow",   "clamp", "convert"};
  return ops.contains(op);
}

bool IsBroadcasting(std::string_view op) {
  static const std::set<std::string_view> ops = {
      "add",     "sub",           "mul",  "div",        "maximum", "minimum",
      "greater", "greater_equal", "less", "less_equal", "equal",   "where"};
  return ops.contains(op);
}

bool IsReduction(std::string_view op) {
  return op == "reduce_sum" || op == "reduce_mean" || op == "reduce_max" || op == "reduce_min";
}

Shape WithDim(const Shape& shape, int axis, std::int64_t dim) {
  std::vector<std::int64_t> dims(shape.dims().begin(), shape.dims().end());
  dims[static_cast<std::size_t>(axis)] = dim;
  return Shape(std::span<const std::int64_t>(dims));
}

std::int64_t Product(const Shape& shape, int begin, int end) {
  std::int64_t product = 1;
  for (int i = begin; i < end; ++i) product *= shape[i];
  return product;
}

class Splitter {
 public:
  Splitter(const Graph& graph, std::int64_t batch, std::int64_t parts)
      : in_(graph), out_(graph), batch_(batch), parts_(parts), axis_(graph.values.size(), kWhole) {}

  std::optional<Graph> Run() {
    for (int id : in_.inputs) {
      if (!Splittable(ShapeOf(id), 0)) return std::nullopt;
      SetAxis(id, 0);
    }
    for (const auto& [id, tensor] : in_.constants) constants_.emplace(id, tensor);
    for (std::size_t n = 0; n < in_.nodes.size(); ++n) {
      const Node& node = in_.nodes[n];
      bool any_split = node.op == "broadcast_to";
      for (int id : node.inputs) any_split = any_split || AxisOf(id) != kWhole;
      if (!any_split) continue;  // Computed from shared values alone.
      const std::optional<int> axis = Visit(node, out_.nodes[n]);
      if (!axis) return std::nullopt;
      if (*axis == kWhole) continue;
      for (int id : node.outputs) {
        if (!Splittable(ShapeOf(id), *axis)) return std::nullopt;
        SetAxis(id, *axis);
      }
    }
    for (int id : in_.outputs) {
      if (AxisOf(id) != 0) return std::nullopt;
    }
    return std::move(out_);
  }

 private:
  const Shape& ShapeOf(int id) const { return in_.values[static_cast<std::size_t>(id)].shape; }
  int AxisOf(int id) const { return axis_[static_cast<std::size_t>(id)]; }
  bool Splittable(const Shape& shape, int axis) const {
    return axis < shape.rank() && shape[axis] > 0 && shape[axis] % batch_ == 0;
  }

  void SetAxis(int id, int axis) {
    axis_[static_cast<std::size_t>(id)] = axis;
    Shape& shape = out_.values[static_cast<std::size_t>(id)].shape;
    shape = WithDim(shape, axis, shape[axis] / parts_);
  }

  // Checks that input `i` of a broadcasting op can be read part by part when
  // the output (of rank `rank`) is split along `axis`.
  bool Align(const Node& node, Node& out, std::size_t i, int rank, int axis) {
    const int id = node.inputs[i];
    const int own = axis - (rank - ShapeOf(id).rank());
    if (AxisOf(id) != kWhole) return AxisOf(id) == own;
    if (own < 0 || ShapeOf(id)[own] == 1) return true;
    return UseOneBlock(id, own, out.inputs[i]);
  }

  // Points `input` at one part's share of a constant that repeats the same
  // block for every example, such as a class token expanded over the batch.
  bool UseOneBlock(int id, int axis, int& input) {
    const auto it = constants_.find(id);
    if (it == constants_.end() || !Splittable(ShapeOf(id), axis)) return false;
    const auto [known, inserted] = blocks_.try_emplace({id, axis}, -1);
    if (inserted) {
      const Tensor whole = it->second.Contiguous();
      const Shape& shape = whole.shape();
      const auto block =
          static_cast<std::size_t>(shape[axis] / batch_ * Product(shape, axis + 1, shape.rank())) *
          DTypeBlockBytes(whole.dtype());
      const auto* bytes = reinterpret_cast<const char*>(whole.raw_data());
      for (std::int64_t o = 0; o < Product(shape, 0, axis); ++o) {
        const char* first = bytes + static_cast<std::size_t>(o * batch_) * block;
        for (std::int64_t b = 1; b < batch_; ++b) {
          if (std::memcmp(first, first + static_cast<std::size_t>(b) * block, block) != 0) {
            return false;
          }
        }
      }
      known->second = static_cast<int>(out_.values.size());
      Tensor part = whole.Slice(axis, 0, shape[axis] / parts_).Contiguous();
      out_.values.push_back({"", part.dtype(), part.shape()});
      out_.constants.emplace_back(known->second, std::move(part));
    }
    if (known->second < 0) return false;
    input = known->second;
    return true;
  }

  static int Normalize(std::int64_t axis, int rank) {
    return static_cast<int>(axis < 0 ? axis + rank : axis);
  }
  static int Attr(const Node& node, const char* key, int rank) {
    return Normalize(node.attrs.at(key).get<std::int64_t>(), rank);
  }

  void SetShapeAttr(const Shape& shape, int axis, Node& out) {
    const Shape part = WithDim(shape, axis, shape[axis] / parts_);
    out.attrs["shape"] = std::vector<std::int64_t>(part.dims().begin(), part.dims().end());
  }

  // The axis every split input of a broadcasting op is split along, counted in
  // the output's rank.
  std::optional<int> BroadcastAxis(const Node& node, Node& out, int rank) {
    int axis = kWhole;
    for (int id : node.inputs) {
      if (AxisOf(id) != kWhole) axis = AxisOf(id) + rank - ShapeOf(id).rank();
    }
    for (std::size_t i = 0; i < node.inputs.size(); ++i) {
      if (!Align(node, out, i, rank, axis)) return std::nullopt;
    }
    return axis;
  }

  // The output's axis, given that some input is split (or the op is a
  // broadcast_to); nothing when the op may mix examples. `out` is the node's
  // copy in the rewritten graph.
  std::optional<int> Visit(const Node& node, Node& out) {
    const std::string& op = node.op;
    const Shape& y = ShapeOf(node.outputs[0]);
    if (IsBroadcasting(op)) return BroadcastAxis(node, out, y.rank());
    if (op == "matmul") return VisitMatMul(node, out, y);
    if (op == "concat") {
      const std::optional<int> axis = BroadcastAxis(node, out, y.rank());
      if (!axis || *axis == Attr(node, "axis", y.rank())) return std::nullopt;
      // Unlike a broadcasting op, a shared piece must really have the axis.
      for (int id : node.inputs) {
        if (ShapeOf(id)[*axis] != y[*axis]) return std::nullopt;
      }
      return axis;
    }
    if (op == "gather") return VisitGather(node);
    if (op == "sdpa") {
      const int axis = AxisOf(node.inputs[0]);
      for (std::size_t i = 0; i < 3; ++i) {
        const int id = node.inputs[i];
        if (AxisOf(id) != axis || ShapeOf(id).rank() != y.rank()) return std::nullopt;
      }
      if (axis >= y.rank() - 2) return std::nullopt;
      if (node.inputs.size() > 3 &&
          (AxisOf(node.inputs[3]) != kWhole || ShapeOf(node.inputs[3]).rank() > 2)) {
        return std::nullopt;
      }
      return axis;
    }

    // The rest read one split input; any others are shared parameters.
    const int axis = AxisOf(node.inputs[0]);
    for (std::size_t i = 1; i < node.inputs.size(); ++i) {
      if (AxisOf(node.inputs[i]) != kWhole) return std::nullopt;
    }
    const Shape& x = ShapeOf(node.inputs[0]);
    const int rank = x.rank();
    if (op == "broadcast_to") return VisitBroadcastTo(axis, x, y, out);
    if (axis == kWhole) return std::nullopt;
    if (IsUnary(op)) return axis;
    if (IsReduction(op) || op == "argmax") {
      std::vector<std::int64_t> axes;
      if (op == "argmax") {
        axes = {node.attrs.at("axis").get<std::int64_t>()};
      } else {
        axes = node.attrs.at("axes").get<std::vector<std::int64_t>>();
      }
      int before = 0;
      for (std::int64_t raw : axes) {
        const int a = Normalize(raw, rank);
        if (a == axis) return std::nullopt;
        if (a < axis) ++before;
      }
      return y.rank() == rank ? axis : axis - before;
    }
    if (op == "softmax" || op == "log_softmax") {
      if (Attr(node, "axis", rank) == axis) return std::nullopt;
      return axis;
    }
    if (op == "top_k" || op == "rms_norm") {
      if (axis == rank - 1) return std::nullopt;
      return axis;
    }
    if (op == "layer_norm") {
      if (axis >= rank - node.attrs.at("num_axes").get<int>()) return std::nullopt;
      return axis;
    }
    if (op == "conv2d" || op == "max_pool2d" || op == "avg_pool2d") {
      if (axis != 0) return std::nullopt;
      return axis;
    }
    if (op == "reshape") {
      // Row-major order is kept, so the blocks stay whole when the same
      // elements lie outside the split axis.
      const std::int64_t outer = Product(x, 0, axis);
      for (int a = 0; a < y.rank(); ++a) {
        if (Product(y, 0, a) == outer && Splittable(y, a)) {
          SetShapeAttr(y, a, out);
          return a;
        }
      }
      return std::nullopt;
    }
    if (op == "squeeze") {
      const int a = Attr(node, "axis", rank);
      if (a == axis) return std::nullopt;
      return a < axis ? axis - 1 : axis;
    }
    if (op == "unsqueeze") return Attr(node, "axis", rank + 1) <= axis ? axis + 1 : axis;
    if (op == "transpose") {
      const auto perm = node.attrs.at("perm").get<std::vector<std::int64_t>>();
      for (int a = 0; a < rank; ++a) {
        if (Normalize(perm[static_cast<std::size_t>(a)], rank) == axis) return a;
      }
      return std::nullopt;
    }
    if (op == "slice") {
      const auto axes = node.attrs.at("axes").get<std::vector<std::int64_t>>();
      const auto starts = node.attrs.at("starts").get<std::vector<std::int64_t>>();
      const auto steps = node.attrs.at("steps").get<std::vector<std::int64_t>>();
      for (std::size_t i = 0; i < axes.size(); ++i) {
        if (Normalize(axes[i], rank) != axis) continue;
        // Only an axis listed but kept whole.
        if (starts[i] != 0 || steps[i] != 1 || y[axis] != x[axis]) return std::nullopt;
        out.attrs["ends"][i] = x[axis] / parts_;
      }
      return axis;
    }
    return std::nullopt;
  }

  std::optional<int> VisitMatMul(const Node& node, Node& out, const Shape& y) {
    const Shape& a = ShapeOf(node.inputs[0]);
    const Shape& b = ShapeOf(node.inputs[1]);
    if (a.rank() < 2 || b.rank() < 2) return std::nullopt;
    const int a_axis = AxisOf(node.inputs[0]);
    const int b_axis = AxisOf(node.inputs[1]);
    if (a_axis == a.rank() - 2 && b_axis == kWhole) return y.rank() - 2;  // Rows of A.
    if (b_axis == b.rank() - 1 && a_axis == kWhole) return y.rank() - 1;  // Columns of B.
    if (a_axis >= a.rank() - 2 || b_axis >= b.rank() - 2) return std::nullopt;
    return BroadcastAxis(node, out, y.rank());
  }

  std::optional<int> VisitGather(const Node& node) {
    const Shape& x = ShapeOf(node.inputs[0]);
    const int along = Attr(node, "axis", x.rank());
    const int x_axis = AxisOf(node.inputs[0]);
    const int index_axis = AxisOf(node.inputs[1]);
    if (x_axis == kWhole) return along + index_axis;
    if (index_axis != kWhole || x_axis == along) return std::nullopt;
    return x_axis < along ? x_axis : x_axis + ShapeOf(node.inputs[1]).rank() - 1;
  }

  std::optional<int> VisitBroadcastTo(int axis, const Shape& x, const Shape& y, Node& out) {
    const int added = y.rank() - x.rank();
    if (axis != kWhole) {
      SetShapeAttr(y, axis + added, out);
      return axis + added;
    }
    // A shared value repeated over a leading axis the size of the batch is the
    // same for every example.
    if (y.rank() > 0 && y[0] == batch_ && (added > 0 || x[0] == 1)) {
      SetShapeAttr(y, 0, out);
      return 0;
    }
    return kWhole;
  }

  const Graph& in_;
  Graph out_;
  const std::int64_t batch_;
  const std::int64_t parts_;
  std::vector<int> axis_;  // By value id of `in_`.
  std::map<int, Tensor> constants_;
  std::map<std::pair<int, int>, int> blocks_;  // (constant, axis) -> its one-part copy, or -1.
};

}  // namespace

std::int64_t BatchSize(const Graph& graph) {
  std::int64_t batch = 0;
  for (int id : graph.inputs) {
    const Shape& shape = graph.values[static_cast<std::size_t>(id)].shape;
    const std::int64_t dim = shape.rank() == 0 ? 1 : shape[0];
    if (batch == 0) batch = dim;
    if (dim != batch) return 1;
  }
  return std::max<std::int64_t>(batch, 1);
}

std::optional<Graph> SplitBatch(const Graph& graph, std::int64_t parts) {
  const std::int64_t batch = BatchSize(graph);
  if (parts <= 1 || batch % parts != 0) return std::nullopt;
  return Splitter(graph, batch, parts).Run();
}

}  // namespace rml::graph

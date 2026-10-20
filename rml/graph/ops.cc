#include "rml/graph/ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/graph.h"
#include "rml/linalg/matmul.h"

namespace rml::graph {
namespace {

using UnaryFn = std::function<Tensor(const Tensor&)>;
using BinaryFn = Tensor (*)(const Tensor&, const Tensor&);

Shape MakeShape(const std::vector<std::int64_t>& dims) {
  return Shape(std::span<const std::int64_t>(dims));
}

std::vector<std::int64_t> Dims(const Shape& s) { return {s.dims().begin(), s.dims().end()}; }

// Reads and checks one node's attributes, naming the node in every error.
class Attrs {
 public:
  explicit Attrs(const Node& node) : node_(node) {}

  Status Error(const std::string& why) const { return InvalidArgumentError(node_.op + ": " + why); }

  Expected<std::int64_t> Int(const char* key) const {
    if (!Has(key) || !Get(key).is_number_integer()) return Missing(key, "an integer");
    return Get(key).get<std::int64_t>();
  }
  Expected<std::int64_t> Int(const char* key, std::int64_t fallback) const {
    return Has(key) ? Int(key) : Expected<std::int64_t>(fallback);
  }
  Expected<float> Float(const char* key) const {
    if (!Has(key) || !Get(key).is_number()) return Missing(key, "a number");
    return Get(key).get<float>();
  }
  Expected<float> Float(const char* key, float fallback) const {
    return Has(key) ? Float(key) : Expected<float>(fallback);
  }
  Expected<bool> Bool(const char* key, bool fallback) const {
    if (!Has(key)) return fallback;
    if (!Get(key).is_boolean()) return Missing(key, "a boolean");
    return Get(key).get<bool>();
  }
  Expected<std::string> String(const char* key) const {
    if (!Has(key) || !Get(key).is_string()) return Missing(key, "a string");
    return Get(key).get<std::string>();
  }
  Expected<std::vector<std::int64_t>> Ints(const char* key) const {
    if (!Has(key) || !Get(key).is_array()) return Missing(key, "an array of integers");
    std::vector<std::int64_t> out;
    for (const Json& v : Get(key)) {
      if (!v.is_number_integer()) return Missing(key, "an array of integers");
      out.push_back(v.get<std::int64_t>());
    }
    return out;
  }

 private:
  bool Has(const char* key) const { return node_.attrs.contains(key); }
  const Json& Get(const char* key) const { return node_.attrs[key]; }
  Status Missing(const char* key, const char* what) const {
    return Error(std::string("attribute \"") + key + "\" must be " + what);
  }

  const Node& node_;
};

Expected<int> Axis(const Attrs& attrs, std::int64_t axis, int rank) {
  if (axis < -rank || axis >= std::max(rank, 1)) {
    return attrs.Error("axis " + std::to_string(axis) + " is out of range for rank " +
                       std::to_string(rank));
  }
  return static_cast<int>(axis < 0 ? axis + rank : axis);
}

Status RequireF32(const Attrs& attrs, std::span<const ValueInfo> inputs) {
  for (const ValueInfo& in : inputs) {
    if (in.dtype != DType::kF32) return attrs.Error("needs f32 inputs");
  }
  return OkStatus();
}

CompiledOp Make(DType dtype, Shape shape, Kernel kernel) {
  return CompiledOp{ValueInfo{"", dtype, std::move(shape)}, std::move(kernel)};
}

Kernel Wrap(UnaryFn fn) {
  return [fn = std::move(fn)](std::span<const Tensor> in) -> Expected<Tensor> { return fn(in[0]); };
}

// fn applied to every element; the hook for elementwise ops core lacks.
Tensor MapF32(const Tensor& x, float (*fn)(float)) {
  const Tensor xc = x.Contiguous();
  Tensor out = Tensor::Empty(x.shape());
  const float* src = xc.data<float>();
  float* dst = out.data<float>();
  for (std::int64_t i = 0; i < x.numel(); ++i) dst[i] = fn(src[i]);
  return out;
}

float Erf(float x) { return std::erf(x); }
float GeluErf(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f)); }

const std::map<std::string_view, UnaryFn>& UnaryOps() {
  static const auto* ops = new std::map<std::string_view, UnaryFn>{
      {"neg", [](const Tensor& x) { return Neg(x); }},
      {"abs", [](const Tensor& x) { return Abs(x); }},
      {"exp", [](const Tensor& x) { return Exp(x); }},
      {"log", [](const Tensor& x) { return Log(x); }},
      {"sqrt", [](const Tensor& x) { return Sqrt(x); }},
      {"rsqrt", [](const Tensor& x) { return Rsqrt(x); }},
      {"tanh", [](const Tensor& x) { return Tanh(x); }},
      {"sigmoid", [](const Tensor& x) { return Sigmoid(x); }},
      {"relu", [](const Tensor& x) { return Relu(x); }},
      {"silu", [](const Tensor& x) { return Silu(x); }},
      {"erf", [](const Tensor& x) { return MapF32(x, Erf); }},
  };
  return *ops;
}

const std::map<std::string_view, BinaryFn>& BinaryOps() {
  static const auto* ops = new std::map<std::string_view, BinaryFn>{
      {"add", Add},         {"sub", Sub},
      {"mul", Mul},         {"div", Div},
      {"maximum", Maximum}, {"minimum", Minimum},
      {"greater", Greater}, {"greater_equal", GreaterEqual},
      {"less", Less},       {"less_equal", LessEqual},
      {"equal", Equal},
  };
  return *ops;
}

Expected<Shape> Broadcast(const Attrs& attrs, std::span<const ValueInfo> inputs) {
  Shape out = inputs[0].shape;
  for (const ValueInfo& in : inputs.subspan(1)) {
    const std::optional<Shape> s = BroadcastShapes(out, in.shape);
    if (!s) {
      return attrs.Error("cannot broadcast " + out.ToString() + " with " + in.shape.ToString());
    }
    out = *s;
  }
  return out;
}

using Compiler = Expected<CompiledOp> (*)(const Attrs&, const Node&, std::span<const ValueInfo>);

Expected<CompiledOp> CompileGelu(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::string approximate, attrs.String("approximate"));
  if (approximate == "tanh")
    return Make(DType::kF32, in[0].shape, Wrap([](const Tensor& x) { return Gelu(x); }));
  if (approximate == "none")
    return Make(DType::kF32, in[0].shape, Wrap([](const Tensor& x) { return MapF32(x, GeluErf); }));
  return attrs.Error("approximate must be \"tanh\" or \"none\"");
}

Expected<CompiledOp> CompilePow(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const float exponent, attrs.Float("exponent"));
  return Make(DType::kF32, in[0].shape,
              Wrap([exponent](const Tensor& x) { return Pow(x, exponent); }));
}

Expected<CompiledOp> CompileClamp(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const float lo, attrs.Float("min", -std::numeric_limits<float>::infinity()));
  RML_ASSIGN_OR_RETURN(const float hi, attrs.Float("max", std::numeric_limits<float>::infinity()));
  if (!(lo <= hi)) return attrs.Error("min must not exceed max");
  return Make(DType::kF32, in[0].shape,
              Wrap([lo, hi](const Tensor& x) { return Clamp(x, lo, hi); }));
}

Expected<CompiledOp> CompileWhere(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(Shape shape, Broadcast(attrs, in));
  return Make(DType::kF32, std::move(shape), [](std::span<const Tensor> x) -> Expected<Tensor> {
    return Where(x[0], x[1], x[2]);
  });
}

enum class ReduceKind { kSum, kMean, kMax, kMin };

template <ReduceKind kKind>
Expected<CompiledOp> CompileReduce(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> raw_axes, attrs.Ints("axes"));
  RML_ASSIGN_OR_RETURN(const bool keep_dims, attrs.Bool("keep_dims", false));
  const int rank = in[0].shape.rank();
  std::vector<int> axes;
  for (std::int64_t a : raw_axes) {
    RML_ASSIGN_OR_RETURN(const int axis, Axis(attrs, a, rank));
    if (std::find(axes.begin(), axes.end(), axis) != axes.end()) {
      return attrs.Error("axis " + std::to_string(axis) + " appears twice");
    }
    if ((kKind == ReduceKind::kMax || kKind == ReduceKind::kMin) && in[0].shape[axis] == 0) {
      return attrs.Error("cannot take the max or min of an empty axis");
    }
    axes.push_back(axis);
  }
  std::vector<std::int64_t> kept = Dims(in[0].shape);
  std::vector<std::int64_t> dropped;
  for (int i = 0; i < rank; ++i) {
    const bool reduced = std::find(axes.begin(), axes.end(), i) != axes.end();
    if (reduced) kept[static_cast<std::size_t>(i)] = 1;
    if (!reduced) dropped.push_back(in[0].shape[i]);
  }
  Shape out = keep_dims ? MakeShape(kept) : MakeShape(dropped);
  return Make(DType::kF32, out, [axes, out](std::span<const Tensor> x) -> Expected<Tensor> {
    // Reducing one axis at a time with keep_dim keeps the other
    // axis numbers valid. Means of means are exact here because
    // every slice along an axis has the same size.
    Tensor t = x[0];
    for (int axis : axes) {
      switch (kKind) {
        case ReduceKind::kSum:
          t = Sum(t, axis, true);
          break;
        case ReduceKind::kMean:
          t = Mean(t, axis, true);
          break;
        case ReduceKind::kMax:
          t = Max(t, axis, true);
          break;
        case ReduceKind::kMin:
          t = Min(t, axis, true);
          break;
      }
    }
    return t.Reshape(out);
  });
}

Expected<CompiledOp> CompileArgMax(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::int64_t raw_axis, attrs.Int("axis"));
  RML_ASSIGN_OR_RETURN(const bool keep_dims, attrs.Bool("keep_dims", false));
  if (in[0].shape.rank() == 0) return attrs.Error("needs rank >= 1");
  RML_ASSIGN_OR_RETURN(const int axis, Axis(attrs, raw_axis, in[0].shape.rank()));
  if (in[0].shape[axis] == 0) return attrs.Error("cannot take the argmax of an empty axis");
  std::vector<std::int64_t> dims = Dims(in[0].shape);
  if (keep_dims) {
    dims[static_cast<std::size_t>(axis)] = 1;
  } else {
    dims.erase(dims.begin() + axis);
  }
  return Make(DType::kI32, MakeShape(dims),
              [axis, keep_dims](std::span<const Tensor> x) -> Expected<Tensor> {
                return ArgMax(x[0], axis, keep_dims);
              });
}

template <bool kLog>
Expected<CompiledOp> CompileSoftmax(const Attrs& attrs, const Node&,
                                    std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::int64_t raw_axis, attrs.Int("axis"));
  if (in[0].shape.rank() == 0) return attrs.Error("needs rank >= 1");
  RML_ASSIGN_OR_RETURN(const int axis, Axis(attrs, raw_axis, in[0].shape.rank()));
  return Make(DType::kF32, in[0].shape, Wrap([axis](const Tensor& x) {
                return kLog ? LogSoftmax(x, axis) : Softmax(x, axis);
              }));
}

Expected<CompiledOp> CompileMatMul(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  std::vector<std::int64_t> a = Dims(in[0].shape);
  std::vector<std::int64_t> b = Dims(in[1].shape);
  if (a.empty() || b.empty()) return attrs.Error("operands need rank >= 1");
  const bool a_vector = a.size() == 1;
  const bool b_vector = b.size() == 1;
  if (a_vector) a.insert(a.begin(), 1);
  if (b_vector) b.push_back(1);
  if (a.back() != b[b.size() - 2]) {
    return attrs.Error("inner dimensions differ: " + in[0].shape.ToString() + " x " +
                       in[1].shape.ToString());
  }
  const std::optional<Shape> batch =
      BroadcastShapes(MakeShape({a.begin(), a.end() - 2}), MakeShape({b.begin(), b.end() - 2}));
  if (!batch) return attrs.Error("batch axes do not broadcast");
  std::vector<std::int64_t> out = Dims(*batch);
  if (!a_vector) out.push_back(a[a.size() - 2]);
  if (!b_vector) out.push_back(b.back());
  return Make(DType::kF32, MakeShape(out), [](std::span<const Tensor> x) -> Expected<Tensor> {
    return linalg::MatMul(x[0], x[1]);
  });
}

Expected<CompiledOp> CompileReshape(const Attrs& attrs, const Node&,
                                    std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> dims, attrs.Ints("shape"));
  for (std::int64_t d : dims) {
    if (d < 0) return attrs.Error("shape dimensions must be non-negative");
  }
  Shape out = MakeShape(dims);
  if (out.NumElements() != in[0].shape.NumElements()) {
    return attrs.Error("cannot reshape " + in[0].shape.ToString() + " to " + out.ToString());
  }
  return Make(in[0].dtype, out, Wrap([out](const Tensor& x) { return x.Reshape(out); }));
}

Expected<CompiledOp> CompileTranspose(const Attrs& attrs, const Node&,
                                      std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> raw, attrs.Ints("perm"));
  const int rank = in[0].shape.rank();
  if (static_cast<int>(raw.size()) != rank) return attrs.Error("perm needs one entry per axis");
  std::vector<int> perm;
  std::vector<bool> seen(static_cast<std::size_t>(rank), false);
  std::vector<std::int64_t> dims;
  for (std::int64_t p : raw) {
    if (p < 0 || p >= rank || seen[static_cast<std::size_t>(p)]) {
      return attrs.Error("perm is not a permutation");
    }
    seen[static_cast<std::size_t>(p)] = true;
    perm.push_back(static_cast<int>(p));
    dims.push_back(in[0].shape[static_cast<int>(p)]);
  }
  return Make(in[0].dtype, MakeShape(dims),
              Wrap([perm](const Tensor& x) { return x.Permute(std::span<const int>(perm)); }));
}

Expected<CompiledOp> CompileBroadcastTo(const Attrs& attrs, const Node&,
                                        std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> dims, attrs.Ints("shape"));
  Shape out = MakeShape(dims);
  const std::optional<Shape> b = BroadcastShapes(in[0].shape, out);
  if (!b || *b != out) {
    return attrs.Error("cannot broadcast " + in[0].shape.ToString() + " to " + out.ToString());
  }
  return Make(in[0].dtype, out, Wrap([out](const Tensor& x) { return x.Expand(out); }));
}

Expected<CompiledOp> CompileSlice(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> raw_axes, attrs.Ints("axes"));
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> starts, attrs.Ints("starts"));
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> ends, attrs.Ints("ends"));
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> steps, attrs.Ints("steps"));
  if (starts.size() != raw_axes.size() || ends.size() != raw_axes.size() ||
      steps.size() != raw_axes.size()) {
    return attrs.Error("axes, starts, ends and steps need the same length");
  }
  struct Cut {
    int axis;
    std::int64_t start, end, step;
  };
  std::vector<Cut> cuts;
  std::vector<std::int64_t> dims = Dims(in[0].shape);
  for (std::size_t i = 0; i < raw_axes.size(); ++i) {
    RML_ASSIGN_OR_RETURN(const int axis, Axis(attrs, raw_axes[i], in[0].shape.rank()));
    if (steps[i] < 1) return attrs.Error("steps must be positive");
    const std::int64_t n = dims[static_cast<std::size_t>(axis)];
    const auto clamp = [n](std::int64_t v) {
      if (v < 0) v = v < -n ? 0 : v + n;
      return std::min(v, n);
    };
    const std::int64_t start = clamp(starts[i]);
    const std::int64_t end = clamp(ends[i]);
    dims[static_cast<std::size_t>(axis)] =
        end > start ? (end - start + steps[i] - 1) / steps[i] : 0;
    cuts.push_back({axis, start, std::max(start, end), steps[i]});
  }
  return Make(in[0].dtype, MakeShape(dims), Wrap([cuts](const Tensor& x) {
                Tensor t = x;
                for (const Cut& c : cuts) t = t.Slice(c.axis, c.start, c.end, c.step);
                return t;
              }));
}

Expected<CompiledOp> CompileConcat(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::int64_t raw_axis, attrs.Int("axis"));
  const int rank = in[0].shape.rank();
  if (rank == 0) return attrs.Error("needs rank >= 1");
  RML_ASSIGN_OR_RETURN(const int axis, Axis(attrs, raw_axis, rank));
  std::vector<std::int64_t> dims = Dims(in[0].shape);
  dims[static_cast<std::size_t>(axis)] = 0;
  for (const ValueInfo& v : in) {
    if (v.dtype != in[0].dtype || v.shape.rank() != rank) {
      return attrs.Error("parts need one dtype and rank");
    }
    for (int i = 0; i < rank; ++i) {
      if (i != axis && v.shape[i] != in[0].shape[i]) {
        return attrs.Error("parts differ off the concat axis: " + v.shape.ToString() + " vs " +
                           in[0].shape.ToString());
      }
    }
    dims[static_cast<std::size_t>(axis)] += v.shape[axis];
  }
  return Make(in[0].dtype, MakeShape(dims),
              [axis](std::span<const Tensor> x) -> Expected<Tensor> { return Concat(x, axis); });
}

Expected<CompiledOp> CompileSqueeze(const Attrs& attrs, const Node&,
                                    std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::int64_t raw_axis, attrs.Int("axis"));
  if (in[0].shape.rank() == 0) return attrs.Error("needs rank >= 1");
  RML_ASSIGN_OR_RETURN(const int axis, Axis(attrs, raw_axis, in[0].shape.rank()));
  if (in[0].shape[axis] != 1) return attrs.Error("axis " + std::to_string(axis) + " is not size 1");
  std::vector<std::int64_t> dims = Dims(in[0].shape);
  dims.erase(dims.begin() + axis);
  return Make(in[0].dtype, MakeShape(dims),
              Wrap([axis](const Tensor& x) { return x.Squeeze(axis); }));
}

Expected<CompiledOp> CompileUnsqueeze(const Attrs& attrs, const Node&,
                                      std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::int64_t raw_axis, attrs.Int("axis"));
  const int rank = in[0].shape.rank() + 1;
  if (raw_axis < -rank || raw_axis >= rank) return attrs.Error("axis out of range");
  const int axis = static_cast<int>(raw_axis < 0 ? raw_axis + rank : raw_axis);
  std::vector<std::int64_t> dims = Dims(in[0].shape);
  dims.insert(dims.begin() + axis, 1);
  return Make(in[0].dtype, MakeShape(dims),
              Wrap([axis](const Tensor& x) { return x.Unsqueeze(axis); }));
}

// 0, 1, 2, ... along `axis` of `shape`, repeated over the other axes.
Expected<CompiledOp> CompileIota(const Attrs& attrs, const Node&, std::span<const ValueInfo>) {
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> raw, attrs.Ints("shape"));
  RML_ASSIGN_OR_RETURN(const std::int64_t raw_axis, attrs.Int("axis", 0));
  RML_ASSIGN_OR_RETURN(const std::string name, attrs.String("dtype"));
  if (name != "f32" && name != "i32") return attrs.Error("dtype must be f32 or i32");
  for (std::int64_t d : raw) {
    if (d < 0) return attrs.Error("shape dimensions must be non-negative");
  }
  const Shape shape = MakeShape(raw);
  if (shape.rank() == 0) return attrs.Error("needs rank >= 1");
  RML_ASSIGN_OR_RETURN(const int axis, Axis(attrs, raw_axis, shape.rank()));
  const DType dtype = name == "f32" ? DType::kF32 : DType::kI32;
  std::int64_t inner = 1;
  for (int i = axis + 1; i < shape.rank(); ++i) inner *= shape[i];
  const std::int64_t size = shape[axis];
  return Make(dtype, shape,
              [shape, dtype, inner, size](std::span<const Tensor>) -> Expected<Tensor> {
                Tensor out = Tensor::Empty(shape, dtype);
                for (std::int64_t i = 0; i < shape.NumElements(); ++i) {
                  const std::int64_t v = (i / inner) % size;
                  if (dtype == DType::kF32) {
                    out.data<float>()[i] = static_cast<float>(v);
                  } else {
                    out.data<std::int32_t>()[i] = static_cast<std::int32_t>(v);
                  }
                }
                return out;
              });
}

Expected<CompiledOp> CompileConvert(const Attrs& attrs, const Node&,
                                    std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::string name, attrs.String("dtype"));
  if (name != "f32" && name != "i32") return attrs.Error("dtype must be f32 or i32");
  const DType dtype = name == "f32" ? DType::kF32 : DType::kI32;
  return Make(dtype, in[0].shape, Wrap([dtype](const Tensor& x) { return x.To(dtype); }));
}

struct OpSpec {
  Compiler compile;
  std::size_t min_inputs;
  std::size_t max_inputs;
  bool f32_only;
};

const std::map<std::string_view, OpSpec>& OtherOps() {
  constexpr std::size_t kAny = std::numeric_limits<std::size_t>::max();
  static const auto* ops = new std::map<std::string_view, OpSpec>{
      {"gelu", {CompileGelu, 1, 1, true}},
      {"pow", {CompilePow, 1, 1, true}},
      {"clamp", {CompileClamp, 1, 1, true}},
      {"where", {CompileWhere, 3, 3, true}},
      {"reduce_sum", {CompileReduce<ReduceKind::kSum>, 1, 1, true}},
      {"reduce_mean", {CompileReduce<ReduceKind::kMean>, 1, 1, true}},
      {"reduce_max", {CompileReduce<ReduceKind::kMax>, 1, 1, true}},
      {"reduce_min", {CompileReduce<ReduceKind::kMin>, 1, 1, true}},
      {"argmax", {CompileArgMax, 1, 1, true}},
      {"softmax", {CompileSoftmax<false>, 1, 1, true}},
      {"log_softmax", {CompileSoftmax<true>, 1, 1, true}},
      {"matmul", {CompileMatMul, 2, 2, true}},
      {"reshape", {CompileReshape, 1, 1, false}},
      {"transpose", {CompileTranspose, 1, 1, false}},
      {"broadcast_to", {CompileBroadcastTo, 1, 1, false}},
      {"slice", {CompileSlice, 1, 1, false}},
      {"concat", {CompileConcat, 1, kAny, false}},
      {"squeeze", {CompileSqueeze, 1, 1, false}},
      {"unsqueeze", {CompileUnsqueeze, 1, 1, false}},
      {"iota", {CompileIota, 0, 0, false}},
      {"convert", {CompileConvert, 1, 1, false}},
  };
  return *ops;
}

}  // namespace

bool IsKnownOp(std::string_view op) {
  return UnaryOps().contains(op) || BinaryOps().contains(op) || OtherOps().contains(op);
}

Expected<CompiledOp> CompileOp(const Node& node, std::span<const ValueInfo> inputs) {
  const Attrs attrs(node);
  if (node.outputs.size() != 1) return attrs.Error("needs exactly one output");
  const auto arity = [&](std::size_t lo, std::size_t hi) -> Status {
    if (inputs.size() < lo || inputs.size() > hi) {
      return attrs.Error("got " + std::to_string(inputs.size()) + " inputs");
    }
    return OkStatus();
  };

  if (const auto it = UnaryOps().find(node.op); it != UnaryOps().end()) {
    RML_RETURN_IF_ERROR(arity(1, 1));
    RML_RETURN_IF_ERROR(RequireF32(attrs, inputs));
    return Make(DType::kF32, inputs[0].shape, Wrap(it->second));
  }
  if (const auto it = BinaryOps().find(node.op); it != BinaryOps().end()) {
    RML_RETURN_IF_ERROR(arity(2, 2));
    RML_RETURN_IF_ERROR(RequireF32(attrs, inputs));
    RML_ASSIGN_OR_RETURN(Shape shape, Broadcast(attrs, inputs));
    const BinaryFn fn = it->second;
    return Make(DType::kF32, std::move(shape),
                [fn](std::span<const Tensor> x) -> Expected<Tensor> { return fn(x[0], x[1]); });
  }
  const auto it = OtherOps().find(node.op);
  if (it == OtherOps().end()) return UnsupportedError("unknown op " + node.op);
  const OpSpec& spec = it->second;
  RML_RETURN_IF_ERROR(arity(spec.min_inputs, spec.max_inputs));
  if (spec.f32_only) RML_RETURN_IF_ERROR(RequireF32(attrs, inputs));
  return spec.compile(attrs, node, inputs);
}

}  // namespace rml::graph

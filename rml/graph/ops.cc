#include "rml/graph/ops.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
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
#include "rml/core/thread_pool.h"
#include "rml/graph/graph.h"
#include "rml/graph/kernels.h"
#include "rml/graph/winograd.h"
#include "rml/linalg/gemm.h"
#include "rml/linalg/matmul.h"

namespace rml::graph {
namespace {

// Floats in one conv2d task's padded input: 1 MB, half of a typical L2.
constexpr std::int64_t kConvBandFloats = std::int64_t{1} << 18;
// Multiply-adds worth a conv2d task of its own: a few microseconds.
constexpr std::int64_t kConvTaskMacs = std::int64_t{1} << 18;
// Above any real stride or padding; keeps the sizes above from overflowing.
constexpr std::int64_t kMaxConvAttr = std::int64_t{1} << 20;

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

// A shape computed from a graph file's numbers, which may be anything.
Expected<Shape> CheckedShape(const Attrs& attrs, const std::vector<std::int64_t>& dims) {
  if (dims.size() > static_cast<std::size_t>(Shape::kMaxRank)) {
    return attrs.Error("a shape has more than " + std::to_string(Shape::kMaxRank) + " axes");
  }
  std::int64_t extent = 1;
  for (std::int64_t d : dims) {
    if (d < 0) return attrs.Error("shape dimensions must be non-negative");
    const std::int64_t step = std::max<std::int64_t>(d, 1);
    if (extent > kMaxElements / step) return attrs.Error("a shape is too large");
    extent *= step;
  }
  return MakeShape(dims);
}

Expected<int> Axis(const Attrs& attrs, std::int64_t axis, int rank) {
  if (axis < -rank || axis >= rank) {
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

// The kernel of a single-output op.
using SingleKernel = std::function<Expected<Tensor>(std::span<const Tensor> inputs)>;

CompiledOp Make(DType dtype, Shape shape, SingleKernel kernel) {
  return CompiledOp{
      {ValueInfo{"", dtype, std::move(shape)}},
      [kernel = std::move(kernel)](std::span<const Tensor> in, std::span<Tensor> out) -> Status {
        RML_ASSIGN_OR_RETURN(out[0], kernel(in));
        return OkStatus();
      }};
}

SingleKernel Wrap(UnaryFn fn) {
  return [fn = std::move(fn)](std::span<const Tensor> in) -> Expected<Tensor> { return fn(in[0]); };
}

// Fast paths (rml/graph/kernels.h) on contiguous f32 data. Strided inputs are
// copied to contiguous first, which costs less than the generic strided loops.
Tensor FastUnary(kernels::Unary op, const Tensor& x) {
  const Tensor xc = x.Contiguous();
  Tensor y = Tensor::Empty(x.shape());
  kernels::UnaryFast(op, xc.data<float>(), y.data<float>(), y.numel(), ThreadPool::Default());
  return y;
}

UnaryFn FastUnaryFn(kernels::Unary op) {
  return [op](const Tensor& x) { return FastUnary(op, x); };
}

// Softmax along the last axis.
Tensor FastSoftmax(const Tensor& x, bool log) {
  const Tensor xc = x.Contiguous();
  Tensor y = Tensor::Empty(x.shape());
  const std::int64_t n = x.rank() == 0 ? 1 : x.dim(-1);
  const std::int64_t rows = n == 0 ? 0 : x.numel() / n;
  kernels::SoftmaxFast(xc.data<float>(), y.data<float>(), rows, n, log, ThreadPool::Default());
  return y;
}

const std::map<std::string_view, kernels::Binary>& FastBinaryOps() {
  static const auto* ops = new std::map<std::string_view, kernels::Binary>{
      {"add", kernels::Binary::kAdd},     {"sub", kernels::Binary::kSub},
      {"mul", kernels::Binary::kMul},     {"div", kernels::Binary::kDiv},
      {"maximum", kernels::Binary::kMax}, {"minimum", kernels::Binary::kMin},
  };
  return *ops;
}

// Filters [O, C, k, k] as the left matrix [O, C k k] of FastConv2d, packed.
linalg::PackedA PackFilters(const Tensor& w_in) {
  const Tensor w = w_in.Contiguous();
  const std::int64_t patch = w.numel() / std::max<std::int64_t>(w.dim(0), 1);
  return linalg::PackedA(linalg::RowMajor(w.data<float>(), w.dim(0), patch, patch));
}

// NCHW convolution as one matrix product per image: the filters [O, C k k]
// times the image's patch columns [C k k, OH OW] gives [O, OH OW], already in
// NCHW order. No patch matrix is formed: for each panel of output positions
// (the micro-kernel's width, 32 columns with AVX-512) and each slice of C k k,
// the patches are copied from the image straight into the packed panel, which
// is then in L1 for all O filters. At stride 1 with AVX-512 even that copy goes:
// the kernel reads the patches where they lie. A task covers a run of panels of one image
// and first copies the input rows they read into a zero-padded band.
Tensor FastConv2d(const Tensor& x_in, const linalg::PackedA& filters, const Tensor* bias_in,
                  std::int64_t k, std::int64_t stride, std::int64_t pad, const Shape& out_shape) {
  const Tensor x = x_in.Contiguous();
  const Tensor bias = bias_in != nullptr ? bias_in->Contiguous() : Tensor();
  const std::int64_t n = x.dim(0), c = x.dim(1), h = x.dim(2), wd = x.dim(3);
  const std::int64_t o = filters.rows(), patch = filters.cols();
  const std::int64_t ow = out_shape[3];
  const std::int64_t positions = out_shape[2] * ow;
  const std::int64_t width = filters.panel_cols();
  const std::int64_t panels = (positions + width - 1) / width;
  Tensor y = Tensor::Empty(out_shape);
  if (y.numel() == 0) return y;

  // Panels per task: a padded band that stays in L2, and with fewer images
  // than threads, enough tasks per image to occupy them all.
  ThreadPool& pool = ThreadPool::Default();
  const std::int64_t row = wd + 2 * pad;
  const std::int64_t band_rows = std::max<std::int64_t>(1, kConvBandFloats / (c * row * stride));
  const std::int64_t tasks_per_image = (pool.available_threads() + n - 1) / n;
  const std::int64_t run = std::clamp<std::int64_t>(
      band_rows * ow / width, 1, (panels + tasks_per_image - 1) / tasks_per_image);
  const std::int64_t runs = (panels + run - 1) / run;

  const float* xv = x.data<float>();
  const float* bv = bias_in != nullptr ? bias.data<float>() : nullptr;
  float* yv = y.data<float>();
  // At stride 1 a run of outputs reads a run of the image at every channel and
  // tap, so the kernel can read the patches where they lie.
  // Rows that would leave the vectors a quarter empty or more are packed.
  const bool in_place =
      stride == 1 && 4 * ow > 3 * ((ow + 15) / 16 * 16) && linalg::ScatteredPanelSupported(filters);
  const auto task = [&](std::int64_t unit, std::vector<float>& band, std::vector<float>& packed,
                        std::vector<std::int64_t>& offsets, kernels::PatchPanel& panel) {
    const float* in = xv + unit / runs * c * h * wd;
    float* out = yv + unit / runs * o * positions;
    const std::int64_t begin = unit % runs * run * width;
    const std::int64_t end = std::min(begin + run * width, positions);
    const std::int64_t oy0 = begin / ow;
    const std::int64_t in_row0 = oy0 * stride - pad;
    const float* image = nullptr;
    std::int64_t plane = h * wd;
    if (pad == 0) {
      image = in + in_row0 * wd;
    } else {
      const std::int64_t in_rows = ((end - 1) / ow - oy0) * stride + k;
      plane = in_rows * row;
      band.assign(static_cast<std::size_t>(c * plane), 0.0f);
      for (std::int64_t ch = 0; ch < c; ++ch) {
        for (std::int64_t r = std::max<std::int64_t>(0, -in_row0);
             r < std::min(in_rows, h - in_row0); ++r) {
          const float* src = in + (ch * h + in_row0 + r) * wd;
          std::copy(src, src + wd, band.data() + ch * plane + r * row + pad);
        }
      }
      image = band.data();
    }
    if (in_place) {
      std::int64_t* offset = offsets.data();
      for (std::int64_t ch = 0; ch < c; ++ch) {
        for (std::int64_t ky = 0; ky < k; ++ky) {
          for (std::int64_t kx = 0; kx < k; ++kx) *offset++ = ch * plane + ky * row + kx;
        }
      }
      // Runs of up to 16 outputs within one output row, two at a time.
      const auto run_length = [&](std::int64_t q) {
        return q < end ? std::min({std::int64_t{16}, ow - q % ow, end - q}) : std::int64_t{0};
      };
      const auto source = [&](std::int64_t q) { return image + (q / ow - oy0) * row + q % ow; };
      for (std::int64_t q = begin; q < end;) {
        const std::int64_t n0 = run_length(q);
        const std::int64_t n1 = run_length(q + n0);
        const std::int64_t q1 = n1 > 0 ? q + n0 : q;
        const linalg::ScatteredPanel runs2{{source(q), source(q1)}, {n0, n1}, {out + q, out + q1}};
        for (std::int64_t p0 = 0; p0 < patch; p0 += linalg::PackedA::kDepth) {
          linalg::GemmScatteredPanel(filters, p0, runs2, offsets.data() + p0, positions, bv);
        }
        q += n0 + n1;
      }
      return;
    }
    for (std::int64_t q = begin; q < end; q += width) {
      const std::int64_t count = std::min(width, end - q);
      kernels::SetPatchPanel(q - oy0 * ow, count, ow, row, stride, width, &panel);
      for (std::int64_t p0 = 0; p0 < patch; p0 += linalg::PackedA::kDepth) {
        const std::int64_t kc = std::min(linalg::PackedA::kDepth, patch - p0);
        kernels::PackPatches(panel, image, plane, row, k, p0, kc, packed.data());
        linalg::GemmPanel(filters, p0, packed.data(), count, out + q, positions, bv);
      }
    }
  };
  const std::int64_t task_macs = o * patch * std::min(run * width, positions);
  const std::int64_t grain = std::max<std::int64_t>(1, kConvTaskMacs / task_macs);
  pool.ParallelFor(0, n * runs, grain, [&](std::int64_t begin, std::int64_t end) {
    std::vector<float> band;
    std::vector<float> packed(static_cast<std::size_t>(linalg::PackedA::kDepth * width));
    std::vector<std::int64_t> offsets(static_cast<std::size_t>(in_place ? patch : 0));
    kernels::PatchPanel panel;
    for (std::int64_t unit = begin; unit < end; ++unit) task(unit, band, packed, offsets, panel);
  });
  return y;
}

Tensor FastPool2d(const Tensor& x_in, std::int64_t kernel, std::int64_t stride, bool max) {
  const Tensor x = x_in.Contiguous();
  const std::int64_t h = x.dim(2), w = x.dim(3);
  Tensor y = Tensor::Empty(
      Shape{x.dim(0), x.dim(1), (h - kernel) / stride + 1, (w - kernel) / stride + 1});
  kernels::Pool2dFast(x.data<float>(), x.dim(0) * x.dim(1), h, w, kernel, stride, max,
                      y.data<float>(), ThreadPool::Default());
  return y;
}

// x's slices along `axis` at the indices, in parallel. Upsampling exported as
// a gather of single floats runs over millions of indices.
Expected<Tensor> FastGather(const Tensor& x_in, int axis, const Tensor& index_in,
                            const Shape& out) {
  const Tensor x = x_in.Contiguous();
  const Tensor index = index_in.Contiguous();
  const std::int32_t* idx = index.data<std::int32_t>();
  const std::int64_t count = index.numel();
  const std::int64_t size = x.dim(axis);
  std::int64_t inner = 1;
  for (int d = axis + 1; d < x.rank(); ++d) inner *= x.dim(d);
  Tensor y = Tensor::Empty(out);
  const float* src = x.data<float>();
  float* dst = y.data<float>();
  constexpr std::int64_t kTaskFloats = 1 << 14;
  ThreadPool& pool = ThreadPool::Default();
  std::atomic<bool> in_range = true;
  pool.ParallelFor(0, count, kTaskFloats, [&](std::int64_t begin, std::int64_t end) {
    if (!kernels::IndicesInRange(idx + begin, end - begin, size)) in_range = false;
  });
  if (!in_range) {
    const auto* bad =
        std::find_if(idx, idx + count, [size](std::int32_t i) { return i < 0 || i >= size; });
    return OutOfRangeError("gather: index " + std::to_string(*bad) + " outside [0, " +
                           std::to_string(size) + ")");
  }
  if (y.numel() == 0) return y;
  const std::int64_t rows = y.numel() / inner;  // (outer, index) pairs.
  const std::int64_t grain = std::max<std::int64_t>(1, kTaskFloats / inner);
  pool.ParallelFor(0, rows, grain, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t r = begin; r < end;) {
      const std::int64_t j = r % count;
      const std::int64_t n = std::min(count - j, end - r);
      const float* plane = src + r / count * size * inner;
      if (inner == 1) {
        kernels::Gather(plane, idx + j, dst + r, n);
      } else {
        for (std::int64_t i = 0; i < n; ++i) {
          std::copy_n(plane + idx[j + i] * inner, inner, dst + (r + i) * inner);
        }
      }
      r += n;
    }
  });
  return y;
}

const std::map<std::string_view, UnaryFn>& UnaryOps() {
  static const auto* ops = new std::map<std::string_view, UnaryFn>{
      {"neg", FastUnaryFn(kernels::Unary::kNeg)},
      {"abs", FastUnaryFn(kernels::Unary::kAbs)},
      {"exp", FastUnaryFn(kernels::Unary::kExp)},
      {"log", FastUnaryFn(kernels::Unary::kLog)},
      {"sqrt", FastUnaryFn(kernels::Unary::kSqrt)},
      {"rsqrt", FastUnaryFn(kernels::Unary::kRsqrt)},
      {"tanh", FastUnaryFn(kernels::Unary::kTanh)},
      {"sigmoid", FastUnaryFn(kernels::Unary::kSigmoid)},
      {"relu", FastUnaryFn(kernels::Unary::kRelu)},
      {"silu", FastUnaryFn(kernels::Unary::kSilu)},
      {"erf", FastUnaryFn(kernels::Unary::kErf)},
      {"sin", FastUnaryFn(kernels::Unary::kSin)},
      {"cos", FastUnaryFn(kernels::Unary::kCos)},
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
    RML_ASSIGN_OR_RETURN(out, CheckedShape(attrs, Dims(*s)));
  }
  return out;
}

using Compiler = Expected<CompiledOp> (*)(const Attrs&, const Node&, std::span<const ValueInfo>);

Expected<CompiledOp> CompileGelu(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::string approximate, attrs.String("approximate"));
  if (approximate == "tanh") {
    return Make(DType::kF32, in[0].shape, Wrap(FastUnaryFn(kernels::Unary::kGeluTanh)));
  }
  if (approximate == "none") {
    return Make(DType::kF32, in[0].shape, Wrap(FastUnaryFn(kernels::Unary::kGeluErf)));
  }
  return attrs.Error("approximate must be \"tanh\" or \"none\"");
}

Expected<CompiledOp> CompilePow(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const float exponent, attrs.Float("exponent"));
  // Exporters lower squares, cubes, square roots and reciprocals to pow.
  const std::map<float, kernels::Unary> exact = {{2.0f, kernels::Unary::kSquare},
                                                 {3.0f, kernels::Unary::kCube},
                                                 {0.5f, kernels::Unary::kSqrt},
                                                 {-0.5f, kernels::Unary::kRsqrt},
                                                 {-1.0f, kernels::Unary::kReciprocal}};
  if (const auto it = exact.find(exponent); it != exact.end()) {
    return Make(DType::kF32, in[0].shape, Wrap(FastUnaryFn(it->second)));
  }
  if (exponent == 1.0f)
    return Make(DType::kF32, in[0].shape, Wrap([](const Tensor& x) { return x; }));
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
  // Reducing a trailing block of axes is a reduction of contiguous rows.
  std::vector<int> sorted = axes;
  std::sort(sorted.begin(), sorted.end());
  bool trailing = !sorted.empty();
  std::int64_t width = 1;
  for (std::size_t i = 0; i < sorted.size(); ++i) {
    trailing = trailing && sorted[i] == rank - static_cast<int>(sorted.size() - i);
    width *= in[0].shape[sorted[i]];
  }
  if (trailing && width > 0) {
    constexpr kernels::Reduce kFast = kKind == ReduceKind::kSum    ? kernels::Reduce::kSum
                                      : kKind == ReduceKind::kMean ? kernels::Reduce::kMean
                                      : kKind == ReduceKind::kMax  ? kernels::Reduce::kMax
                                                                   : kernels::Reduce::kMin;
    return Make(DType::kF32, out, [out, width](std::span<const Tensor> x) -> Expected<Tensor> {
      const Tensor xc = x[0].Contiguous();
      Tensor y = Tensor::Empty(out);
      kernels::ReduceRowsFast(kFast, xc.data<float>(), y.data<float>(), xc.numel() / width, width,
                              ThreadPool::Default());
      return y;
    });
  }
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
  if (axis == in[0].shape.rank() - 1) {
    return Make(DType::kF32, in[0].shape,
                Wrap([](const Tensor& x) { return FastSoftmax(x, kLog); }));
  }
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
  RML_ASSIGN_OR_RETURN(Shape shape, CheckedShape(attrs, out));
  return Make(DType::kF32, std::move(shape), [](std::span<const Tensor> x) -> Expected<Tensor> {
    return linalg::MatMul(x[0], x[1]);
  });
}

Expected<CompiledOp> CompileReshape(const Attrs& attrs, const Node&,
                                    std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> dims, attrs.Ints("shape"));
  RML_ASSIGN_OR_RETURN(const Shape out, CheckedShape(attrs, dims));
  if (out.NumElements() != in[0].shape.NumElements()) {
    return attrs.Error("cannot reshape " + in[0].shape.ToString() + " to " + out.ToString());
  }
  return Make(in[0].dtype, out, Wrap([out](const Tensor& x) {
                std::optional<Tensor> view = x.TryView(out);
                return view ? *std::move(view) : x.Reshape(out);
              }));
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
  RML_ASSIGN_OR_RETURN(const Shape out, CheckedShape(attrs, dims));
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
    // A step past the axis takes one element however long it is.
    const std::int64_t step = std::min(steps[i], std::max<std::int64_t>(n, 1));
    dims[static_cast<std::size_t>(axis)] = end > start ? (end - start + step - 1) / step : 0;
    cuts.push_back({axis, start, std::max(start, end), step});
  }
  return Make(in[0].dtype, MakeShape(dims), Wrap([cuts](const Tensor& x) {
                Tensor t = x;
                for (const Cut& c : cuts) t = t.Slice(c.axis, c.start, c.end, c.step);
                return t;
              }));
}

// f32 concat as block copies: viewed as [outer, dim(axis) * inner], each part
// contributes one contiguous block per outer index, so the whole op is
// outer * parts memcpys, split across the pool when there is enough to copy.
Tensor ConcatBlocks(std::span<const Tensor> parts, int axis, const Shape& out_shape) {
  std::vector<Tensor> dense;
  dense.reserve(parts.size());
  for (const Tensor& p : parts) dense.push_back(p.IsContiguous() ? p : p.Contiguous());
  std::int64_t outer = 1;
  for (int i = 0; i < axis; ++i) outer *= out_shape[i];
  std::int64_t inner = 1;
  for (int i = axis + 1; i < out_shape.rank(); ++i) inner *= out_shape[i];
  const auto num_parts = static_cast<std::int64_t>(dense.size());
  std::vector<std::int64_t> block(dense.size()), start(dense.size());
  std::int64_t row = 0;
  for (std::size_t p = 0; p < dense.size(); ++p) {
    block[p] = dense[p].dim(axis) * inner;
    start[p] = row;
    row += block[p];
  }
  Tensor out = Tensor::Empty(out_shape);
  float* y = out.data<float>();
  const auto copy = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t unit = begin; unit < end; ++unit) {
      const std::int64_t o = unit / num_parts;
      const auto p = static_cast<std::size_t>(unit % num_parts);
      const float* src = dense[p].data<float>() + o * block[p];
      std::copy(src, src + block[p], y + o * row + start[p]);
    }
  };
  // Below 1 MB a single thread copies in well under the time it takes to wake
  // pool workers that went idle during the serial ops before the concat.
  constexpr std::int64_t kParallelFloats = 1 << 18;
  if (outer * row >= kParallelFloats) {
    ThreadPool::Default().ParallelFor(0, outer * num_parts, 1, copy);
  } else {
    copy(0, outer * num_parts);
  }
  return out;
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
  RML_ASSIGN_OR_RETURN(const Shape out_shape, CheckedShape(attrs, dims));
  if (in[0].dtype != DType::kF32) {
    return Make(in[0].dtype, out_shape,
                [axis](std::span<const Tensor> x) -> Expected<Tensor> { return Concat(x, axis); });
  }
  return Make(in[0].dtype, out_shape,
              [axis, out_shape](std::span<const Tensor> x) -> Expected<Tensor> {
                return ConcatBlocks(x, axis, out_shape);
              });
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
  RML_ASSIGN_OR_RETURN(Shape shape, CheckedShape(attrs, dims));
  return Make(in[0].dtype, std::move(shape),
              Wrap([axis](const Tensor& x) { return x.Unsqueeze(axis); }));
}

// 0, 1, 2, ... along `axis` of `shape`, repeated over the other axes.
Expected<CompiledOp> CompileIota(const Attrs& attrs, const Node&, std::span<const ValueInfo>) {
  RML_ASSIGN_OR_RETURN(const std::vector<std::int64_t> raw, attrs.Ints("shape"));
  RML_ASSIGN_OR_RETURN(const std::int64_t raw_axis, attrs.Int("axis", 0));
  RML_ASSIGN_OR_RETURN(const std::string name, attrs.String("dtype"));
  if (name != "f32" && name != "i32") return attrs.Error("dtype must be f32 or i32");
  RML_ASSIGN_OR_RETURN(const Shape shape, CheckedShape(attrs, raw));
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

Expected<CompiledOp> CompileLayerNorm(const Attrs& attrs, const Node&,
                                      std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::int64_t num_axes, attrs.Int("num_axes", 1));
  RML_ASSIGN_OR_RETURN(const float eps, attrs.Float("eps"));
  const Shape& shape = in[0].shape;
  if (num_axes < 1 || num_axes > shape.rank()) return attrs.Error("num_axes out of range");
  if (in.size() == 2) return attrs.Error("takes x, or x with weight and bias");
  std::int64_t width = 1;
  for (int i = shape.rank() - static_cast<int>(num_axes); i < shape.rank(); ++i) width *= shape[i];
  if (width == 0) return attrs.Error("cannot normalize over an empty axis");
  for (std::size_t i = 1; i < in.size(); ++i) {
    if (in[i].shape.NumElements() != width) {
      return attrs.Error("weight and bias need " + std::to_string(width) + " elements, got " +
                         in[i].shape.ToString());
    }
  }
  return Make(DType::kF32, shape, [width, eps](std::span<const Tensor> x) -> Expected<Tensor> {
    const Tensor xc = x[0].Contiguous();
    const Tensor weight = x.size() == 3 ? x[1].Contiguous() : Tensor();
    const Tensor bias = x.size() == 3 ? x[2].Contiguous() : Tensor();
    Tensor out = Tensor::Empty(xc.shape());
    kernels::LayerNormFast(xc.data<float>(), weight.defined() ? weight.data<float>() : nullptr,
                           bias.defined() ? bias.data<float>() : nullptr, out.data<float>(),
                           xc.numel() / width, width, eps, ThreadPool::Default());
    return out;
  });
}

Expected<CompiledOp> CompileConv2d(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::int64_t stride, attrs.Int("stride", 1));
  RML_ASSIGN_OR_RETURN(const std::int64_t padding, attrs.Int("padding", 0));
  const Shape& x = in[0].shape;
  const Shape& w = in[1].shape;
  if (x.rank() != 4 || w.rank() != 4) return attrs.Error("needs x [N, C, H, W] and w [O, C, k, k]");
  if (w[2] != w[3]) return attrs.Error("needs a square kernel, got " + w.ToString());
  if (x[1] != w[1]) {
    return attrs.Error("x has " + std::to_string(x[1]) + " channels, w expects " +
                       std::to_string(w[1]));
  }
  if (in.size() == 3 && in[2].shape != Shape{w[0]}) return attrs.Error("bias must be [O]");
  if (stride < 1 || stride > kMaxConvAttr || padding < 0 || padding > kMaxConvAttr) {
    return attrs.Error("needs stride >= 1 and padding >= 0, both at most " +
                       std::to_string(kMaxConvAttr));
  }
  if (w[0] < 1 || w[1] < 1) return attrs.Error("needs at least one channel in and out");
  if (w[2] < 1 || x[2] + 2 * padding < w[2] || x[3] + 2 * padding < w[2]) {
    return attrs.Error("kernel does not fit the padded image");
  }
  const std::int64_t oh = (x[2] + 2 * padding - w[2]) / stride + 1;
  const std::int64_t ow = (x[3] + 2 * padding - w[2]) / stride + 1;
  RML_ASSIGN_OR_RETURN(const Shape out, CheckedShape(attrs, {x[0], w[0], oh, ow}));
  return Make(DType::kF32, out,
              [stride, padding, out](std::span<const Tensor> t) -> Expected<Tensor> {
                return FastConv2d(t[0], PackFilters(t[1]), t.size() == 3 ? &t[2] : nullptr,
                                  t[1].dim(2), stride, padding, out);
              });
}

Expected<CompiledOp> CompileMaxPool2d(const Attrs& attrs, const Node&,
                                      std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::int64_t kernel, attrs.Int("kernel"));
  RML_ASSIGN_OR_RETURN(const std::int64_t stride, attrs.Int("stride", kernel));
  const Shape& x = in[0].shape;
  if (x.rank() != 4) return attrs.Error("needs x [N, C, H, W]");
  if (kernel < 1 || stride < 1 || x[2] < kernel || x[3] < kernel) {
    return attrs.Error("needs 1 <= kernel <= H, W and stride >= 1");
  }
  return Make(DType::kF32,
              Shape{x[0], x[1], (x[2] - kernel) / stride + 1, (x[3] - kernel) / stride + 1},
              [kernel, stride](std::span<const Tensor> t) -> Expected<Tensor> {
                return FastPool2d(t[0], kernel, stride, /*max=*/true);
              });
}

Expected<CompiledOp> CompileGather(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::int64_t raw_axis, attrs.Int("axis"));
  if (in[0].dtype != DType::kF32 || in[1].dtype != DType::kI32) {
    return attrs.Error("needs f32 x and i32 index");
  }
  if (in[0].shape.rank() == 0) return attrs.Error("needs rank >= 1");
  RML_ASSIGN_OR_RETURN(const int axis, Axis(attrs, raw_axis, in[0].shape.rank()));
  std::vector<std::int64_t> dims;
  const std::vector<std::int64_t> x = Dims(in[0].shape);
  dims.insert(dims.end(), x.begin(), x.begin() + axis);
  for (std::int64_t d : in[1].shape.dims()) dims.push_back(d);
  dims.insert(dims.end(), x.begin() + axis + 1, x.end());
  RML_ASSIGN_OR_RETURN(const Shape out, CheckedShape(attrs, dims));
  return Make(DType::kF32, out, [axis, out](std::span<const Tensor> t) -> Expected<Tensor> {
    return FastGather(t[0], axis, t[1], out);
  });
}

Expected<CompiledOp> CompileRmsNorm(const Attrs& attrs, const Node&,
                                    std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const float eps, attrs.Float("eps"));
  const Shape& shape = in[0].shape;
  if (shape.rank() == 0 || shape[shape.rank() - 1] == 0) return attrs.Error("needs a last axis");
  const std::int64_t width = shape[shape.rank() - 1];
  if (in.size() == 2 && in[1].shape != Shape{width}) {
    return attrs.Error("weight must be [" + std::to_string(width) + "]");
  }
  return Make(DType::kF32, shape, [width, eps](std::span<const Tensor> x) -> Expected<Tensor> {
    const Tensor xc = x[0].Contiguous();
    const Tensor weight = x.size() == 2 ? x[1].Contiguous() : Tensor();
    Tensor out = Tensor::Empty(xc.shape());
    const std::int64_t rows = xc.numel() / width;
    for (std::int64_t r = 0; r < rows; ++r) {
      const float* src = xc.data<float>() + r * width;
      float* dst = out.data<float>() + r * width;
      double sum_sq = 0;
      for (std::int64_t i = 0; i < width; ++i) sum_sq += static_cast<double>(src[i]) * src[i];
      const auto inv =
          static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(width) + eps));
      for (std::int64_t i = 0; i < width; ++i) {
        dst[i] = src[i] * inv * (weight.defined() ? weight.data<float>()[i] : 1.0f);
      }
    }
    return out;
  });
}

Expected<CompiledOp> CompileAvgPool2d(const Attrs& attrs, const Node&,
                                      std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::int64_t kernel, attrs.Int("kernel"));
  RML_ASSIGN_OR_RETURN(const std::int64_t stride, attrs.Int("stride", kernel));
  const Shape& x = in[0].shape;
  if (x.rank() != 4) return attrs.Error("needs x [N, C, H, W]");
  if (kernel < 1 || stride < 1 || x[2] < kernel || x[3] < kernel) {
    return attrs.Error("needs 1 <= kernel <= H, W and stride >= 1");
  }
  const Shape out{x[0], x[1], (x[2] - kernel) / stride + 1, (x[3] - kernel) / stride + 1};
  return Make(DType::kF32, out, [kernel, stride](std::span<const Tensor> t) -> Expected<Tensor> {
    return FastPool2d(t[0], kernel, stride, /*max=*/false);
  });
}

// softmax(q k^T scale + mask) v over the last two axes; leading axes broadcast
// as in matmul. A causal mask hides key j from query i when j > i + (tk - tq),
// so a query block at the end of a longer key sequence sees its whole past.
Expected<CompiledOp> CompileSdpa(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const bool causal, attrs.Bool("causal", false));
  const Shape& q = in[0].shape;
  const Shape& k = in[1].shape;
  const Shape& v = in[2].shape;
  if (q.rank() < 2 || k.rank() != q.rank() || v.rank() != q.rank()) {
    return attrs.Error("q, k and v need one rank >= 2");
  }
  const int r = q.rank();
  const std::int64_t tq = q[r - 2];
  const std::int64_t tk = k[r - 2];
  if (k[r - 1] != q[r - 1] || v[r - 2] != tk) {
    return attrs.Error("needs q [..., Tq, D], k [..., Tk, D], v [..., Tk, Dv]");
  }
  RML_ASSIGN_OR_RETURN(const float scale,
                       attrs.Float("scale", 1.0f / std::sqrt(static_cast<float>(q[r - 1]))));
  std::vector<std::int64_t> qb = Dims(q);
  std::vector<std::int64_t> kb = Dims(k);
  std::vector<std::int64_t> vb = Dims(v);
  const std::optional<Shape> qk =
      BroadcastShapes(MakeShape({qb.begin(), qb.end() - 2}), MakeShape({kb.begin(), kb.end() - 2}));
  const std::optional<Shape> batch =
      qk ? BroadcastShapes(*qk, MakeShape({vb.begin(), vb.end() - 2})) : std::nullopt;
  if (!batch) return attrs.Error("batch axes do not broadcast");
  if (in.size() == 4) {
    const std::optional<Shape> m = BroadcastShapes(in[3].shape, Shape{tq, tk});
    if (in[3].shape.rank() > 2 || !m || *m != (Shape{tq, tk})) {
      return attrs.Error("mask must broadcast to [Tq, Tk]");
    }
  }
  std::vector<std::int64_t> out = Dims(*batch);
  out.push_back(tq);
  out.push_back(v[r - 1]);
  // The scores are an intermediate [..., Tq, Tk] of their own.
  std::vector<std::int64_t> scores_shape = Dims(*batch);
  scores_shape.push_back(tq);
  scores_shape.push_back(tk);
  RML_RETURN_IF_ERROR(CheckedShape(attrs, scores_shape).status());
  RML_ASSIGN_OR_RETURN(Shape shape, CheckedShape(attrs, out));
  return Make(DType::kF32, std::move(shape),
              [causal, scale, tq, tk](std::span<const Tensor> t) -> Expected<Tensor> {
                const int rank = t[0].rank();
                Tensor scores =
                    Mul(linalg::MatMul(t[0], t[1].Transpose(rank - 2, rank - 1)), scale);
                if (t.size() == 4) scores = Add(scores, t[3]);
                if (causal) {
                  float* s = scores.data<float>();
                  for (std::int64_t base = 0; base < scores.numel(); base += tq * tk) {
                    for (std::int64_t i = 0; i < tq; ++i) {
                      for (std::int64_t j = i + (tk - tq) + 1; j < tk; ++j) {
                        if (j >= 0) s[base + i * tk + j] = -std::numeric_limits<float>::infinity();
                      }
                    }
                  }
                }
                return linalg::MatMul(FastSoftmax(scores, false), t[2]);
              });
}

// The k largest entries of each row along the last axis, in descending order,
// with their i32 indices; ties go to the lower index.
Expected<CompiledOp> CompileTopK(const Attrs& attrs, const Node&, std::span<const ValueInfo> in) {
  RML_ASSIGN_OR_RETURN(const std::int64_t k, attrs.Int("k"));
  const Shape& shape = in[0].shape;
  if (shape.rank() == 0) return attrs.Error("needs rank >= 1");
  const std::int64_t n = shape[shape.rank() - 1];
  if (k < 0 || k > n) return attrs.Error("k must be in [0, " + std::to_string(n) + "]");
  std::vector<std::int64_t> dims = Dims(shape);
  dims.back() = k;
  const Shape out = MakeShape(dims);
  CompiledOp op;
  op.outputs = {ValueInfo{"", DType::kF32, out}, ValueInfo{"", DType::kI32, out}};
  op.kernel = [k, n, out](std::span<const Tensor> x, std::span<Tensor> y) -> Status {
    const Tensor xc = x[0].Contiguous();
    Tensor values = Tensor::Empty(out);
    Tensor indices = Tensor::Empty(out, DType::kI32);
    const std::int64_t rows = n == 0 ? 0 : xc.numel() / n;
    std::vector<std::int32_t> order(static_cast<std::size_t>(n));
    for (std::int64_t r = 0; r < rows; ++r) {
      const float* row = xc.data<float>() + r * n;
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + k, order.end(),
                        [row](std::int32_t a, std::int32_t b) {
                          return row[a] > row[b] || (row[a] == row[b] && a < b);
                        });
      for (std::int64_t i = 0; i < k; ++i) {
        const std::int32_t j = order[static_cast<std::size_t>(i)];
        values.data<float>()[r * k + i] = row[j];
        indices.data<std::int32_t>()[r * k + i] = j;
      }
    }
    y[0] = std::move(values);
    y[1] = std::move(indices);
    return OkStatus();
  };
  return op;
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
      {"top_k", {CompileTopK, 1, 1, true}},
      {"convert", {CompileConvert, 1, 1, false}},
      {"layer_norm", {CompileLayerNorm, 1, 3, true}},
      {"rms_norm", {CompileRmsNorm, 1, 2, true}},
      {"conv2d", {CompileConv2d, 2, 3, true}},
      {"max_pool2d", {CompileMaxPool2d, 1, 1, true}},
      {"avg_pool2d", {CompileAvgPool2d, 1, 1, true}},
      {"gather", {CompileGather, 2, 2, false}},
      {"sdpa", {CompileSdpa, 3, 4, true}},
  };
  return *ops;
}

}  // namespace

std::optional<kernels::Operand> FastOperandLayout(const Shape& operand, const Shape& out) {
  const int rank = out.rank();
  if (operand.NumElements() == 1) return kernels::Operand::kScalar;
  if (operand == out) return kernels::Operand::kFull;
  if (rank == 0 || operand.rank() > rank) return std::nullopt;
  std::vector<std::int64_t> padded(static_cast<std::size_t>(rank - operand.rank()), 1);
  for (std::int64_t d : operand.dims()) padded.push_back(d);
  bool row = padded.back() == out[rank - 1];
  bool column = padded.back() == 1;
  for (int i = 0; i + 1 < rank; ++i) {
    row = row && padded[static_cast<std::size_t>(i)] == 1;
    column = column && padded[static_cast<std::size_t>(i)] == out[i];
  }
  if (row) return kernels::Operand::kRow;
  if (column) return kernels::Operand::kColumn;
  return std::nullopt;
}

std::optional<std::int64_t> ColumnSplit(const Shape& operand, const Shape& out) {
  const int rank = out.rank();
  if (operand.rank() > rank || operand.NumElements() == 1 ||
      operand.NumElements() == out.NumElements()) {
    return std::nullopt;
  }
  std::vector<std::int64_t> padded(static_cast<std::size_t>(rank - operand.rank()), 1);
  for (std::int64_t d : operand.dims()) padded.push_back(d);
  int p = rank;
  while (p > 0 && padded[static_cast<std::size_t>(p - 1)] == 1) --p;
  std::int64_t n = 1;
  for (int i = p; i < rank; ++i) n *= out[i];
  for (int i = 0; i < p; ++i) {
    if (padded[static_cast<std::size_t>(i)] != out[i]) return std::nullopt;
  }
  return n;
}

std::optional<kernels::Operand> SplitLayout(const Shape& operand, const Shape& out,
                                            std::int64_t n) {
  if (operand.NumElements() == 1) return kernels::Operand::kScalar;
  if (operand.NumElements() == out.NumElements()) return kernels::Operand::kFull;
  if (ColumnSplit(operand, out) == n) return kernels::Operand::kColumn;
  return std::nullopt;
}

bool IsKnownOp(std::string_view op) {
  return UnaryOps().contains(op) || BinaryOps().contains(op) || OtherOps().contains(op);
}

namespace {

Expected<CompiledOp> CompileAny(const Node& node, std::span<const ValueInfo> inputs);

}  // namespace

std::shared_ptr<const linalg::PackedB> PackWeight(const Tensor& w, PackedWeights* packed) {
  if (packed != nullptr) {
    if (const auto it = packed->find(&w); it != packed->end()) return it->second;
  }
  const Tensor weight = w.Contiguous();
  auto b = std::make_shared<const linalg::PackedB>(
      linalg::RowMajor(weight.data<float>(), weight.dim(0), weight.dim(1), weight.dim(1)));
  if (packed != nullptr) (*packed)[&w] = b;
  return b;
}

bool PacksWeight(const Shape& a, const Tensor& w) {
  return w.rank() == 2 && w.dtype() == DType::kF32 && a.rank() >= 2 &&
         linalg::PackedBPays(a.NumElements() / std::max<std::int64_t>(a[a.rank() - 1], 1));
}

Kernel MatMulAddKernel(const MatMulAdd& op, PackedWeights* packed) {
  std::vector<std::shared_ptr<const linalg::PackedB>> weights = {PackWeight(*op.weight, packed)};
  if (op.second != nullptr) weights.push_back(PackWeight(*op.second, packed));
  return [weights = std::move(weights), row = op.row, full = op.full, out_shape = op.out_shape](
             std::span<const Tensor> in, std::span<Tensor> out) -> Status {
    std::vector<linalg::PackedProduct> terms = {{&in[0], weights[0].get()}};
    if (weights.size() == 2) terms.push_back({&in.back(), weights[1].get()});
    out[0] = linalg::MatMulPacked(terms, row ? &in[1] : nullptr, full ? &in[row ? 2 : 1] : nullptr)
                 .Reshape(out_shape);
    return OkStatus();
  };
}

Expected<CompiledOp> CompileOp(const Node& node, std::span<const ValueInfo> inputs,
                               std::span<const Tensor* const> constants, PackedWeights* packed) {
  RML_ASSIGN_OR_RETURN(CompiledOp op, CompileAny(node, inputs));
  if (op.outputs.size() != node.outputs.size()) {
    return InvalidArgumentError(node.op + ": produces " + std::to_string(op.outputs.size()) +
                                " outputs, the node lists " + std::to_string(node.outputs.size()));
  }
  if (node.op == "matmul" && constants.size() == 2 && constants[1] != nullptr) {
    // A product against a constant weight, with enough rows to gain from a
    // packed copy: pack it once now.
    const Tensor& w = *constants[1];
    if (PacksWeight(inputs[0].shape, w)) {
      const std::shared_ptr<const linalg::PackedB> b = PackWeight(w, packed);
      op.kernel = [b](std::span<const Tensor> in, std::span<Tensor> out) -> Status {
        out[0] = linalg::MatMulPacked(in[0], *b);
        return OkStatus();
      };
    }
  }
  if (node.op == "conv2d" && constants.size() >= 2 && constants[1] != nullptr) {
    // Constant filters: pack them once now.
    const Tensor& w = *constants[1];
    const Attrs attrs(node);
    if (w.dim(2) == 3 && *attrs.Int("stride", 1) == 1 &&
        kernels::WinogradFilters::Pays(w.dim(0), w.dim(1), op.outputs[0].shape[0],
                                       op.outputs[0].shape[2], op.outputs[0].shape[3])) {
      const Tensor values = w.Contiguous();
      const auto points = std::make_shared<const kernels::WinogradFilters>(values.data<float>(),
                                                                           w.dim(0), w.dim(1));
      op.kernel = [points, padding = *attrs.Int("padding", 0), out = op.outputs[0].shape](
                      std::span<const Tensor> in, std::span<Tensor> outs) {
        const Tensor x = in[0].Contiguous();
        const Tensor bias = in.size() == 3 ? in[2].Contiguous() : Tensor();
        outs[0] = Tensor::Empty(out);
        kernels::WinogradConv2d(*points, x.data<float>(), x.dim(0), x.dim(2), x.dim(3), padding,
                                in.size() == 3 ? bias.data<float>() : nullptr,
                                outs[0].data<float>(), ThreadPool::Default());
        return OkStatus();
      };
      return op;
    }
    const auto filters = std::make_shared<const linalg::PackedA>(PackFilters(w));
    op.kernel = [filters, k = w.dim(2), stride = *attrs.Int("stride", 1),
                 padding = *attrs.Int("padding", 0),
                 out = op.outputs[0].shape](std::span<const Tensor> in, std::span<Tensor> outs) {
      outs[0] =
          FastConv2d(in[0], *filters, in.size() == 3 ? &in[2] : nullptr, k, stride, padding, out);
      return OkStatus();
    };
  }
  return op;
}

namespace {

Expected<CompiledOp> CompileAny(const Node& node, std::span<const ValueInfo> inputs) {
  const Attrs attrs(node);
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
    const auto fast = FastBinaryOps().find(node.op);
    std::optional<kernels::Operand> al = FastOperandLayout(inputs[0].shape, shape);
    std::optional<kernels::Operand> bl = FastOperandLayout(inputs[1].shape, shape);
    std::int64_t n = shape.rank() == 0 ? 1 : shape[shape.rank() - 1];
    if (!al || !bl) {
      // A per-channel operand such as [N, C, 1, 1] against [N, C, H, W] is
      // one value per row of the [N C, H W] view.
      for (const ValueInfo& in : inputs) {
        const std::optional<std::int64_t> split = ColumnSplit(in.shape, shape);
        if (!split) continue;
        al = SplitLayout(inputs[0].shape, shape, *split);
        bl = SplitLayout(inputs[1].shape, shape, *split);
        n = *split;
        break;
      }
    }
    if (fast != FastBinaryOps().end() && al && bl) {
      const kernels::Binary op = fast->second;
      const std::int64_t rows = n == 0 ? 0 : shape.NumElements() / n;
      return Make(DType::kF32, shape,
                  [op, a_layout = *al, b_layout = *bl, rows, n,
                   shape](std::span<const Tensor> x) -> Expected<Tensor> {
                    const Tensor a = x[0].Contiguous();
                    const Tensor b = x[1].Contiguous();
                    Tensor y = Tensor::Empty(shape);
                    kernels::BinaryFast(op, a.data<float>(), a_layout, b.data<float>(), b_layout,
                                        y.data<float>(), rows, n, ThreadPool::Default());
                    return y;
                  });
    }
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

}  // namespace
}  // namespace rml::graph

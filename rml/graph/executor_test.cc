#include "rml/graph/executor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/graph.h"
#include "rml/graph/ops.h"
#include "rml/graph/shape_inference.h"
#include "rml/linalg/matmul.h"

namespace rml::graph {
namespace {

constexpr float kTol = 1e-6f;

Json TypeJson(DType dtype, const Shape& shape) {
  Json dims = Json::array();
  for (std::int64_t d : shape.dims()) dims.push_back(d);
  return {{"dtype", dtype == DType::kI32 ? "i32" : "f32"}, {"shape", dims}};
}

// A graph whose inputs feed one node; `out` is the recorded output type.
Json OneOpJson(const std::string& op, const std::vector<Tensor>& inputs, DType out_dtype,
               const Shape& out_shape, Json attrs = Json::object()) {
  Json values = Json::array();
  Json ids = Json::array();
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    values.push_back(TypeJson(inputs[i].dtype(), inputs[i].shape()));
    ids.push_back(i);
  }
  values.push_back(TypeJson(out_dtype, out_shape));
  const int out = static_cast<int>(inputs.size());
  return {{"format", "rml-graph"},
          {"version", 1},
          {"values", values},
          {"inputs", ids},
          {"outputs", {out}},
          {"nodes", {{{"op", op}, {"inputs", ids}, {"outputs", {out}}, {"attrs", attrs}}}}};
}

Expected<Executor> Build(const Json& j) {
  RML_ASSIGN_OR_RETURN(Graph g, ParseGraph(j.dump(), nullptr));
  return Executor::Create(std::move(g));
}

// Runs one op and returns its single output; fails the test if anything errs.
Tensor RunOne(const std::string& op, const std::vector<Tensor>& inputs, DType out_dtype,
              const Shape& out_shape, Json attrs = Json::object()) {
  Expected<Executor> e = Build(OneOpJson(op, inputs, out_dtype, out_shape, std::move(attrs)));
  EXPECT_TRUE(e.has_value()) << e.status().ToString();
  if (!e) return Tensor();
  Expected<std::vector<Tensor>> out = e->Run(inputs);
  EXPECT_TRUE(out.has_value()) << out.status().ToString();
  if (!out) return Tensor();
  return (*out)[0];
}

void ExpectTensorNear(const Tensor& got, const Tensor& want, float tol = kTol) {
  ASSERT_TRUE(got.defined());
  ASSERT_EQ(got.shape(), want.shape());
  ASSERT_EQ(got.dtype(), want.dtype());
  const Tensor g = got.Contiguous();
  const Tensor w = want.Contiguous();
  for (std::int64_t i = 0; i < g.numel(); ++i) {
    if (g.dtype() == DType::kI32) {
      EXPECT_EQ(g.data<std::int32_t>()[i], w.data<std::int32_t>()[i]) << "element " << i;
    } else {
      EXPECT_NEAR(g.data<float>()[i], w.data<float>()[i], tol) << "element " << i;
    }
  }
}

Tensor Sample(const Shape& shape, float scale = 1.0f, float shift = 0.0f) {
  Tensor t = Tensor::Empty(shape);
  for (std::int64_t i = 0; i < t.numel(); ++i) {
    t.data<float>()[i] = shift + scale * std::sin(0.7f * static_cast<float>(i) + 0.3f);
  }
  return t;
}

struct UnaryCase {
  const char* op;
  std::function<Tensor(const Tensor&)> reference;
  bool positive_input;
};

class UnaryOpTest : public testing::TestWithParam<UnaryCase> {};

TEST_P(UnaryOpTest, MatchesCoreOp) {
  const UnaryCase& c = GetParam();
  const Tensor x = c.positive_input ? Sample({2, 3}, 1.0f, 1.5f) : Sample({2, 3}, 2.0f);
  ExpectTensorNear(RunOne(c.op, {x}, DType::kF32, x.shape()), c.reference(x));
}

Tensor MapRef(const Tensor& x, double (*fn)(double)) {
  Tensor out = Tensor::Empty(x.shape());
  for (std::int64_t i = 0; i < x.numel(); ++i) {
    out.data<float>()[i] = static_cast<float>(fn(x.data<float>()[i]));
  }
  return out;
}

Tensor ErfReference(const Tensor& x) {
  Tensor out = Tensor::Empty(x.shape());
  for (std::int64_t i = 0; i < x.numel(); ++i) out.data<float>()[i] = std::erf(x.data<float>()[i]);
  return out;
}

INSTANTIATE_TEST_SUITE_P(
    Ops, UnaryOpTest,
    testing::Values(UnaryCase{"neg", [](const Tensor& x) { return Neg(x); }, false},
                    UnaryCase{"abs", [](const Tensor& x) { return Abs(x); }, false},
                    UnaryCase{"exp", [](const Tensor& x) { return Exp(x); }, false},
                    UnaryCase{"log", [](const Tensor& x) { return Log(x); }, true},
                    UnaryCase{"sqrt", [](const Tensor& x) { return Sqrt(x); }, true},
                    UnaryCase{"rsqrt", [](const Tensor& x) { return Rsqrt(x); }, true},
                    UnaryCase{"tanh", [](const Tensor& x) { return Tanh(x); }, false},
                    UnaryCase{"sigmoid", [](const Tensor& x) { return Sigmoid(x); }, false},
                    UnaryCase{"relu", [](const Tensor& x) { return Relu(x); }, false},
                    UnaryCase{"silu", [](const Tensor& x) { return Silu(x); }, false},
                    UnaryCase{"erf", ErfReference, false},
                    UnaryCase{"sin", [](const Tensor& x) { return MapRef(x, std::sin); }, false},
                    UnaryCase{"cos", [](const Tensor& x) { return MapRef(x, std::cos); }, false}),
    [](const testing::TestParamInfo<UnaryCase>& p) { return std::string(p.param.op); });

struct BinaryCase {
  const char* op;
  Tensor (*reference)(const Tensor&, const Tensor&);
};

class BinaryOpTest : public testing::TestWithParam<BinaryCase> {};

TEST_P(BinaryOpTest, BroadcastsLikeCoreOp) {
  const BinaryCase& c = GetParam();
  const Tensor a = Sample({2, 1, 3}, 2.0f);
  const Tensor b = Sample({4, 3}, 1.0f, 2.5f);  // Positive so div is well defined.
  ExpectTensorNear(RunOne(c.op, {a, b}, DType::kF32, Shape{2, 4, 3}), c.reference(a, b));
}

TEST_P(BinaryOpTest, BroadcastsAPerChannelOperand) {
  const BinaryCase& c = GetParam();
  const Tensor x = Sample({2, 3, 4, 5}, 2.0f, 2.5f);
  const Tensor per_channel = Sample({2, 3, 1, 1}, 1.0f, 2.5f);
  const Tensor channel_only = Sample({3, 1, 1}, 1.0f, 2.5f);
  ExpectTensorNear(RunOne(c.op, {x, per_channel}, DType::kF32, Shape{2, 3, 4, 5}),
                   c.reference(x, per_channel));
  ExpectTensorNear(RunOne(c.op, {per_channel, x}, DType::kF32, Shape{2, 3, 4, 5}),
                   c.reference(per_channel, x));
  ExpectTensorNear(RunOne(c.op, {x, channel_only}, DType::kF32, Shape{2, 3, 4, 5}),
                   c.reference(x, channel_only));
}

TEST(ExecutorTest, ColumnSplitFindsTheTrailingOnes) {
  EXPECT_EQ(ColumnSplit(Shape{2, 3, 1, 1}, Shape{2, 3, 4, 5}), 20);
  EXPECT_EQ(ColumnSplit(Shape{3, 1}, Shape{2, 3, 4}), std::nullopt);
  EXPECT_EQ(ColumnSplit(Shape{2, 3, 1}, Shape{2, 3, 4}), 4);
  EXPECT_EQ(ColumnSplit(Shape{1, 3, 1, 1}, Shape{2, 3, 4, 5}), std::nullopt);
  EXPECT_EQ(ColumnSplit(Shape{1}, Shape{2, 3}), std::nullopt);
  EXPECT_EQ(ColumnSplit(Shape{2, 3}, Shape{2, 3}), std::nullopt);
  EXPECT_EQ(SplitLayout(Shape{2, 3, 1, 1}, Shape{2, 3, 4, 5}, 20), kernels::Operand::kColumn);
  EXPECT_EQ(SplitLayout(Shape{2, 3, 4, 5}, Shape{2, 3, 4, 5}, 20), kernels::Operand::kFull);
  EXPECT_EQ(SplitLayout(Shape{1, 3, 4, 5}, Shape{2, 3, 4, 5}, 20), std::nullopt);
}

INSTANTIATE_TEST_SUITE_P(
    Ops, BinaryOpTest,
    testing::Values(BinaryCase{"add", Add}, BinaryCase{"sub", Sub}, BinaryCase{"mul", Mul},
                    BinaryCase{"div", Div}, BinaryCase{"maximum", Maximum},
                    BinaryCase{"minimum", Minimum}, BinaryCase{"greater", Greater},
                    BinaryCase{"greater_equal", GreaterEqual}, BinaryCase{"less", Less},
                    BinaryCase{"less_equal", LessEqual}, BinaryCase{"equal", Equal}),
    [](const testing::TestParamInfo<BinaryCase>& p) { return std::string(p.param.op); });

TEST(ExecutorTest, GeluBothForms) {
  const Tensor x = Tensor::FromValues(Shape{3}, {-1.0f, 0.5f, 2.0f});
  ExpectTensorNear(RunOne("gelu", {x}, DType::kF32, x.shape(), {{"approximate", "tanh"}}), Gelu(x));
  const Tensor exact = Tensor::FromValues(
      Shape{3}, {-0.15865525393f, 0.34573123063f, 1.95449973610f});  // 0.5 x (1 + erf(x / sqrt 2))
  ExpectTensorNear(RunOne("gelu", {x}, DType::kF32, x.shape(), {{"approximate", "none"}}), exact,
                   1e-6f);
}

TEST(ExecutorTest, PowAndClamp) {
  const Tensor x = Tensor::FromValues(Shape{3}, {0.5f, 2.0f, 3.0f});
  ExpectTensorNear(RunOne("pow", {x}, DType::kF32, x.shape(), {{"exponent", 3.0}}),
                   Tensor::FromValues(Shape{3}, {0.125f, 8.0f, 27.0f}));
  ExpectTensorNear(RunOne("clamp", {x}, DType::kF32, x.shape(), {{"min", 1.0}, {"max", 2.5}}),
                   Tensor::FromValues(Shape{3}, {1.0f, 2.0f, 2.5f}));
  ExpectTensorNear(RunOne("clamp", {x}, DType::kF32, x.shape(), {{"min", 1.0}}),
                   Tensor::FromValues(Shape{3}, {1.0f, 2.0f, 3.0f}));
}

TEST(ExecutorTest, WhereBroadcastsAllThree) {
  const Tensor cond = Tensor::FromValues(Shape{2, 1}, {1.0f, 0.0f});
  const Tensor a = Tensor::FromValues(Shape{3}, {1.0f, 2.0f, 3.0f});
  const Tensor b = Tensor::Scalar(-1.0f);
  ExpectTensorNear(RunOne("where", {cond, a, b}, DType::kF32, Shape{2, 3}),
                   Tensor::FromValues(Shape{2, 3}, {1, 2, 3, -1, -1, -1}));
}

TEST(ExecutorTest, ReducesOverSeveralAxes) {
  const Tensor x = Sample({2, 3, 4});
  const Json axes = {0, -1};
  ExpectTensorNear(RunOne("reduce_sum", {x}, DType::kF32, Shape{3}, {{"axes", axes}}),
                   Sum(Sum(x, 2), 0), 1e-5f);
  ExpectTensorNear(RunOne("reduce_mean", {x}, DType::kF32, Shape{1, 3, 1},
                          {{"axes", axes}, {"keep_dims", true}}),
                   Mean(Mean(x, 2, true), 0, true), 1e-6f);
  ExpectTensorNear(RunOne("reduce_max", {x}, DType::kF32, Shape{3}, {{"axes", axes}}),
                   Max(Max(x, 2), 0));
  ExpectTensorNear(RunOne("reduce_min", {x}, DType::kF32, Shape{2, 4}, {{"axes", {1}}}), Min(x, 1));
  ExpectTensorNear(RunOne("reduce_sum", {x}, DType::kF32, Shape{}, {{"axes", {0, 1, 2}}}),
                   Tensor::Scalar(SumAll(x)), 1e-5f);
}

TEST(ExecutorTest, ArgMaxIsI32) {
  const Tensor x = Tensor::FromValues(Shape{2, 3}, {1, 5, 2, 7, 0, 7});
  ExpectTensorNear(RunOne("argmax", {x}, DType::kI32, Shape{2}, {{"axis", 1}}),
                   Tensor::FromValues<std::int32_t>(Shape{2}, std::vector<std::int32_t>{1, 0}));
}

TEST(ExecutorTest, SoftmaxAndLogSoftmax) {
  const Tensor x = Sample({2, 5}, 3.0f);
  ExpectTensorNear(RunOne("softmax", {x}, DType::kF32, x.shape(), {{"axis", -1}}), Softmax(x, -1));
  ExpectTensorNear(RunOne("log_softmax", {x}, DType::kF32, x.shape(), {{"axis", 0}}),
                   LogSoftmax(x, 0));
}

TEST(ExecutorTest, MatMulBroadcastsBatchesAndVectors) {
  const Tensor a = Sample({2, 3, 4});
  const Tensor b = Sample({4, 5}, 0.5f);
  ExpectTensorNear(RunOne("matmul", {a, b}, DType::kF32, Shape{2, 3, 5}), linalg::MatMulRef(a, b),
                   1e-5f);
  const Tensor v = Sample({4});
  ExpectTensorNear(RunOne("matmul", {a, v}, DType::kF32, Shape{2, 3}), linalg::MatMulRef(a, v),
                   1e-5f);
  ExpectTensorNear(RunOne("matmul", {v, b}, DType::kF32, Shape{5}), linalg::MatMulRef(v, b), 1e-5f);
}

TEST(ExecutorTest, MatMulAgainstAConstantWeightPacksItOnce) {
  // 48 rows of A: enough that the weight is packed when the graph loads.
  const Tensor a = Sample(Shape{2, 24, 7});
  const Tensor w = Sample(Shape{7, 5}, 0.5f, 0.1f);
  Json data = Json::array();
  for (std::int64_t i = 0; i < w.numel(); ++i) data.push_back(w.data<float>()[i]);
  const Json j = {{"format", "rml-graph"},
                  {"version", 1},
                  {"values",
                   {TypeJson(DType::kF32, a.shape()), TypeJson(DType::kF32, w.shape()),
                    TypeJson(DType::kF32, Shape{2, 24, 5})}},
                  {"inputs", {0}},
                  {"outputs", {2}},
                  {"constants", {{{"value", 1}, {"data", data}}}},
                  {"nodes", {{{"op", "matmul"}, {"inputs", {0, 1}}, {"outputs", {2}}}}}};
  Expected<Executor> e = Build(j);
  ASSERT_TRUE(e.has_value()) << e.status().ToString();
  const std::vector<Tensor> inputs = {a};
  for (int run = 0; run < 2; ++run) {
    Expected<std::vector<Tensor>> out = e->Run(inputs);
    ASSERT_TRUE(out.has_value()) << out.status().ToString();
    ExpectTensorNear((*out)[0], linalg::MatMulRef(a, w), 1e-5f);
  }
}

TEST(ExecutorTest, MatMulsSharingAConstantWeightShareOnePackedCopy) {
  const Tensor a = Sample(Shape{48, 7});
  const Tensor w = Sample(Shape{7, 7}, 0.5f, 0.1f);
  Json data = Json::array();
  for (std::int64_t i = 0; i < w.numel(); ++i) data.push_back(w.data<float>()[i]);
  const Json node1 = {{"op", "matmul"}, {"inputs", {0, 1}}, {"outputs", {2}}};
  const Json node2 = {{"op", "matmul"}, {"inputs", {2, 1}}, {"outputs", {3}}};
  const Json j = {{"format", "rml-graph"},
                  {"version", 1},
                  {"values",
                   {TypeJson(DType::kF32, a.shape()), TypeJson(DType::kF32, w.shape()),
                    TypeJson(DType::kF32, a.shape()), TypeJson(DType::kF32, a.shape())}},
                  {"inputs", {0}},
                  {"outputs", {3}},
                  {"constants", {{{"value", 1}, {"data", data}}}},
                  {"nodes", {node1, node2}}};
  Expected<Executor> e = Build(j);
  ASSERT_TRUE(e.has_value()) << e.status().ToString();
  const std::vector<Tensor> inputs = {a};
  Expected<std::vector<Tensor>> out = e->Run(inputs);
  ASSERT_TRUE(out.has_value()) << out.status().ToString();
  ExpectTensorNear((*out)[0], linalg::MatMulRef(linalg::MatMulRef(a, w), w), 1e-5f);

  const std::vector<ValueInfo> in = {{"", DType::kF32, a.shape()}, {"", DType::kF32, w.shape()}};
  const std::vector<const Tensor*> constants = {nullptr, &w};
  Node node;
  node.op = "matmul";
  node.inputs = {0, 1};
  node.outputs = {2};
  PackedWeights packed;
  ASSERT_TRUE(CompileOp(node, in, constants, &packed).has_value());
  ASSERT_TRUE(CompileOp(node, in, constants, &packed).has_value());
  EXPECT_EQ(packed.size(), 1u);
}

TEST(ExecutorTest, ShapeOps) {
  const Tensor x = Tensor::Arange(6).Reshape({2, 3});
  ExpectTensorNear(RunOne("reshape", {x}, DType::kF32, Shape{3, 2}, {{"shape", {3, 2}}}),
                   x.Reshape({3, 2}));
  ExpectTensorNear(RunOne("transpose", {x}, DType::kF32, Shape{3, 2}, {{"perm", {1, 0}}}),
                   Tensor::FromValues(Shape{3, 2}, {0, 3, 1, 4, 2, 5}));
  ExpectTensorNear(RunOne("broadcast_to", {x}, DType::kF32, Shape{2, 2, 3}, {{"shape", {2, 2, 3}}}),
                   Tensor::FromValues(Shape{2, 2, 3}, {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5}));
  ExpectTensorNear(RunOne("unsqueeze", {x}, DType::kF32, Shape{2, 1, 3}, {{"axis", 1}}),
                   x.Reshape({2, 1, 3}));
  ExpectTensorNear(
      RunOne("squeeze", {x.Reshape({2, 1, 3})}, DType::kF32, Shape{2, 3}, {{"axis", 1}}), x);
  ExpectTensorNear(RunOne("convert", {x}, DType::kI32, x.shape(), {{"dtype", "i32"}}),
                   x.To(DType::kI32));
}

TEST(ExecutorTest, SliceFollowsPythonRules) {
  const Tensor x = Tensor::Arange(20).Reshape({4, 5});
  const Json attrs = {{"axes", {0, 1}},
                      {"starts", {1, -4}},
                      {"ends", {std::int64_t{9223372036854775807}, 5}},
                      {"steps", {2, 2}}};
  ExpectTensorNear(RunOne("slice", {x}, DType::kF32, Shape{2, 2}, attrs),
                   Tensor::FromValues(Shape{2, 2}, {6, 8, 16, 18}));
  const Json empty = {{"axes", {1}}, {"starts", {4}}, {"ends", {2}}, {"steps", {1}}};
  EXPECT_EQ(RunOne("slice", {x}, DType::kF32, Shape{4, 0}, empty).shape(), (Shape{4, 0}));
}

TEST(ExecutorTest, ConcatJoinsParts) {
  const Tensor a = Tensor::Arange(4).Reshape({2, 2});
  const Tensor b = Tensor::FromValues(Shape{2, 1}, {9, 8});
  ExpectTensorNear(RunOne("concat", {a, b}, DType::kF32, Shape{2, 3}, {{"axis", -1}}),
                   Tensor::FromValues(Shape{2, 3}, {0, 1, 9, 2, 3, 8}));
}

// The f32 block-copy concat must match core Concat exactly on every axis, for
// strided inputs, and above the size where it splits across threads.
TEST(ExecutorTest, ConcatBlocksMatchesCoreConcat) {
  for (const std::int64_t scale : {1, 600}) {
    const Tensor a = Tensor::Arange(2 * 3 * 4 * 8 * scale).Reshape({2, 3, 4, 8 * scale});
    const Tensor b = Neg(a);
    for (const int axis : {0, 1, 3}) {
      SCOPED_TRACE("axis " + std::to_string(axis) + " scale " + std::to_string(scale));
      const Tensor want = Concat(std::vector<Tensor>{a, b, a}, axis);
      ExpectTensorNear(RunOne("concat", {a, b, a}, DType::kF32, want.shape(), {{"axis", axis}}),
                       want, 0.0f);
    }
    const Tensor t = a.Transpose(2, 3);
    const Tensor u = b.Transpose(2, 3);
    const Tensor want = Concat(std::vector<Tensor>{t, u}, 1);
    ExpectTensorNear(RunOne("concat", {t, u}, DType::kF32, want.shape(), {{"axis", 1}}), want,
                     0.0f);
  }
}

TEST(ExecutorTest, IotaCountsAlongItsAxis) {
  ExpectTensorNear(
      RunOne("iota", {}, DType::kI32, Shape{2, 3},
             {{"shape", {2, 3}}, {"axis", 1}, {"dtype", "i32"}}),
      Tensor::FromValues<std::int32_t>(Shape{2, 3}, std::vector<std::int32_t>{0, 1, 2, 0, 1, 2}));
  ExpectTensorNear(RunOne("iota", {}, DType::kF32, Shape{2, 3},
                          {{"shape", {2, 3}}, {"axis", 0}, {"dtype", "f32"}}),
                   Tensor::FromValues(Shape{2, 3}, {0, 0, 0, 1, 1, 1}));
}

// Direct-loop convolution, the definition the unfold + GEMM path must match.
Tensor ConvReference(const Tensor& x, const Tensor& w, const Tensor* bias, std::int64_t stride,
                     std::int64_t pad) {
  const std::int64_t n = x.dim(0), c = x.dim(1), h = x.dim(2), wd = x.dim(3);
  const std::int64_t o = w.dim(0), k = w.dim(2);
  const std::int64_t oh = (h + 2 * pad - k) / stride + 1, ow = (wd + 2 * pad - k) / stride + 1;
  Tensor y = Tensor::Zeros({n, o, oh, ow});
  for (std::int64_t b = 0; b < n; ++b) {
    for (std::int64_t f = 0; f < o; ++f) {
      for (std::int64_t i = 0; i < oh; ++i) {
        for (std::int64_t j = 0; j < ow; ++j) {
          double acc = bias != nullptr ? bias->At<float>({f}) : 0.0;
          for (std::int64_t ch = 0; ch < c; ++ch) {
            for (std::int64_t di = 0; di < k; ++di) {
              for (std::int64_t dj = 0; dj < k; ++dj) {
                const std::int64_t yy = i * stride + di - pad, xx = j * stride + dj - pad;
                if (yy < 0 || yy >= h || xx < 0 || xx >= wd) continue;
                acc += static_cast<double>(x.At<float>({b, ch, yy, xx})) *
                       w.At<float>({f, ch, di, dj});
              }
            }
          }
          y.At<float>({b, f, i, j}) = static_cast<float>(acc);
        }
      }
    }
  }
  return y;
}

TEST(ExecutorTest, Conv2dMatchesDirectLoop) {
  const Tensor x = Sample({2, 3, 7, 6});
  const Tensor w = Sample({4, 3, 3, 3}, 0.5f);
  const Tensor b = Sample({4});
  ExpectTensorNear(
      RunOne("conv2d", {x, w, b}, DType::kF32, Shape{2, 4, 4, 3}, {{"stride", 2}, {"padding", 1}}),
      ConvReference(x, w, &b, 2, 1), 1e-5f);
  ExpectTensorNear(RunOne("conv2d", {x, w}, DType::kF32, Shape{2, 4, 5, 4}),
                   ConvReference(x, w, nullptr, 1, 0), 1e-5f);
}

// Stride-1 convolutions over wide enough rows run as shifted products of the
// padded image; cover padding 0, 1 and 2, filter groups and one image.
TEST(ExecutorTest, ShiftedConv2dMatchesDirectLoop) {
  for (const auto& [n, o, k, pad] :
       {std::tuple<std::int64_t, std::int64_t, std::int64_t, std::int64_t>{2, 40, 3, 1},
        {3, 8, 3, 0},
        {1, 70, 5, 2},
        {1, 4, 3, 1}}) {
    const std::int64_t c = 8, h = 9, wd = 20;
    const Tensor x = Sample({n, c, h, wd});
    const Tensor w = Sample({o, c, k, k}, 0.5f);
    const Tensor b = Sample({o});
    const Shape out{n, o, h + 2 * pad - k + 1, wd + 2 * pad - k + 1};
    ExpectTensorNear(RunOne("conv2d", {x, w, b}, DType::kF32, out, {{"padding", pad}}),
                     ConvReference(x, w, &b, 1, pad), 1e-5f);
  }
}

// Constant filters are laid out tap-major when the graph loads; check that path
// with and without a constant bias, over two runs.
TEST(ExecutorTest, ShiftedConv2dWithConstantFiltersMatchesDirectLoop) {
  const Tensor x = Sample({2, 8, 9, 20});
  const Tensor w = Sample({40, 8, 3, 3}, 0.5f);
  const Tensor b = Sample({40});
  const Shape out{2, 40, 9, 20};
  for (const bool with_bias : {false, true}) {
    Json values = {TypeJson(DType::kF32, x.shape()), TypeJson(DType::kF32, w.shape())};
    Json ids = {0, 1};
    Json constants = Json::array();
    for (const Tensor* t : {&w, &b}) {
      if (t == &b && !with_bias) continue;
      Json data = Json::array();
      for (std::int64_t i = 0; i < t->numel(); ++i) data.push_back(t->data<float>()[i]);
      constants.push_back({{"value", t == &w ? 1 : 2}, {"data", data}});
    }
    if (with_bias) {
      values.push_back(TypeJson(DType::kF32, b.shape()));
      ids.push_back(2);
    }
    const int y = with_bias ? 3 : 2;
    values.push_back(TypeJson(DType::kF32, out));
    const Json j = {
        {"format", "rml-graph"},
        {"version", 1},
        {"values", values},
        {"inputs", {0}},
        {"outputs", {y}},
        {"constants", constants},
        {"nodes",
         {{{"op", "conv2d"}, {"inputs", ids}, {"outputs", {y}}, {"attrs", {{"padding", 1}}}}}}};
    Expected<Executor> e = Build(j);
    ASSERT_TRUE(e.has_value()) << e.status().ToString();
    const std::vector<Tensor> inputs = {x};
    for (int run = 0; run < 2; ++run) {
      Expected<std::vector<Tensor>> got = e->Run(inputs);
      ASSERT_TRUE(got.has_value()) << got.status().ToString();
      ExpectTensorNear((*got)[0], ConvReference(x, w, with_bias ? &b : nullptr, 1, 1), 1e-5f);
    }
  }
}

TEST(ExecutorTest, Pools) {
  const Tensor x = Tensor::Arange(16).Reshape({1, 1, 4, 4});
  ExpectTensorNear(RunOne("max_pool2d", {x}, DType::kF32, Shape{1, 1, 2, 2}, {{"kernel", 2}}),
                   Tensor::FromValues(Shape{1, 1, 2, 2}, {5, 7, 13, 15}));
  ExpectTensorNear(RunOne("avg_pool2d", {x}, DType::kF32, Shape{1, 1, 2, 2}, {{"kernel", 2}}),
                   Tensor::FromValues(Shape{1, 1, 2, 2}, {2.5f, 4.5f, 10.5f, 12.5f}));
  ExpectTensorNear(
      RunOne("avg_pool2d", {x}, DType::kF32, Shape{1, 1, 2, 2}, {{"kernel", 3}, {"stride", 1}}),
      Tensor::FromValues(Shape{1, 1, 2, 2}, {5, 6, 9, 10}));
}

TEST(ExecutorTest, GatherTakesAlongAnAxis) {
  const Tensor x = Tensor::Arange(6).Reshape({3, 2});
  const Tensor index =
      Tensor::FromValues<std::int32_t>(Shape{2, 2}, std::vector<std::int32_t>{2, 0, 1, 1});
  ExpectTensorNear(RunOne("gather", {x, index}, DType::kF32, Shape{2, 2, 2}, {{"axis", 0}}),
                   Tensor::FromValues(Shape{2, 2, 2}, {4, 5, 0, 1, 2, 3, 2, 3}));
}

TEST(ExecutorTest, GatherMatchesIndexSelect) {
  const Tensor x = Sample({3, 70, 5}, 1.0f, 0.0f);
  // Enough indices to split across threads: single floats (the last axis),
  // several outer slices, and whole rows.
  for (const auto& [axis, count] : {std::pair<int, std::int64_t>{2, 9001}, {1, 4001}, {0, 301}}) {
    std::vector<std::int32_t> values(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] =
          static_cast<std::int32_t>((i * 7919 + i / 3) % static_cast<std::size_t>(x.dim(axis)));
    }
    const Tensor index = Tensor::FromValues<std::int32_t>(Shape{count}, values);
    const Tensor want = IndexSelect(x, axis, index);
    ExpectTensorNear(RunOne("gather", {x, index}, DType::kF32, want.shape(), {{"axis", axis}}),
                     want, 0.0f);
  }
}

TEST(ExecutorTest, GatherReportsAnOutOfRangeIndex) {
  const Tensor x = Tensor::Arange(6).Reshape({3, 2});
  const Tensor index = Tensor::FromValues<std::int32_t>(Shape{1}, std::vector<std::int32_t>{3});
  Expected<Executor> e = Build(OneOpJson("gather", {x, index}, DType::kF32, {1, 2}, {{"axis", 0}}));
  ASSERT_TRUE(e.has_value()) << e.status().ToString();
  const std::vector<Tensor> inputs = {x, index};
  EXPECT_EQ(e->Run(inputs).status().code(), StatusCode::kOutOfRange);
}

TEST(ExecutorTest, LayerNormOverTrailingAxes) {
  const Tensor x = Sample({2, 2, 3}, 2.0f, 0.5f);
  for (int num_axes : {1, 2}) {
    const Shape stats = num_axes == 1 ? Shape{2, 2, 1} : Shape{2, 1, 1};
    Tensor mean = Mean(x, -1, true);
    Tensor var = Mean(Square(Sub(x, mean)), -1, true);
    if (num_axes == 2) {
      mean = Mean(Mean(x, -1, true), -2, true);
      var = Mean(Mean(Square(Sub(x, mean)), -1, true), -2, true);
    }
    ASSERT_EQ(mean.shape(), stats);
    const Tensor want = Div(Sub(x, mean), Sqrt(Add(var, 1e-5f)));
    ExpectTensorNear(
        RunOne("layer_norm", {x}, DType::kF32, x.shape(), {{"num_axes", num_axes}, {"eps", 1e-5}}),
        want, 1e-5f);
  }
  const Tensor w = Sample({3}, 1.0f, 1.0f);
  const Tensor b = Sample({3}, 0.3f);
  const Tensor want =
      Add(Mul(Div(Sub(x, Mean(x, -1, true)),
                  Sqrt(Add(Mean(Square(Sub(x, Mean(x, -1, true))), -1, true), 1e-5f))),
              w),
          b);
  ExpectTensorNear(RunOne("layer_norm", {x, w, b}, DType::kF32, x.shape(), {{"eps", 1e-5}}), want,
                   1e-5f);
}

TEST(ExecutorTest, RmsNorm) {
  const Tensor x = Sample({2, 4}, 2.0f);
  const Tensor w = Sample({4}, 1.0f, 1.0f);
  const Tensor want = Mul(Mul(x, Rsqrt(Add(Mean(Square(x), -1, true), 1e-6f))), w);
  ExpectTensorNear(RunOne("rms_norm", {x, w}, DType::kF32, x.shape(), {{"eps", 1e-6}}), want,
                   1e-5f);
}

Tensor SdpaReference(const Tensor& q, const Tensor& k, const Tensor& v, bool causal) {
  const std::int64_t tq = q.dim(-2), tk = k.dim(-2);
  Tensor scores = Mul(linalg::MatMulRef(q, k.Transpose(-2, -1)),
                      1.0f / std::sqrt(static_cast<float>(q.dim(-1))));
  if (causal) {
    Tensor mask = Tensor::Zeros({tq, tk});
    for (std::int64_t i = 0; i < tq; ++i) {
      for (std::int64_t j = i + tk - tq + 1; j < tk; ++j) mask.At<float>({i, j}) = -1e30f;
    }
    scores = Add(scores, mask);
  }
  return linalg::MatMulRef(Softmax(scores, -1), v);
}

TEST(ExecutorTest, SdpaMatchesComposition) {
  const Tensor q = Sample({2, 3, 4});
  const Tensor k = Sample({2, 5, 4}, 0.8f, 0.1f);
  const Tensor v = Sample({2, 5, 6}, 1.5f);
  ExpectTensorNear(RunOne("sdpa", {q, k, v}, DType::kF32, Shape{2, 3, 6}),
                   SdpaReference(q, k, v, false), 1e-5f);
  ExpectTensorNear(RunOne("sdpa", {q, k, v}, DType::kF32, Shape{2, 3, 6}, {{"causal", true}}),
                   SdpaReference(q, k, v, true), 1e-5f);
  const Tensor mask = Tensor::FromValues(Shape{5}, {0, 0, -1e30f, 0, 0});
  ExpectTensorNear(
      RunOne("sdpa", {q, k, v, mask}, DType::kF32, Shape{2, 3, 6}, {{"scale", 0.5}}),
      linalg::MatMulRef(
          Softmax(Add(Mul(linalg::MatMulRef(q, k.Transpose(-2, -1)), 0.5f), mask), -1), v),
      1e-5f);
}

// Two dense layers with a shared input and constants: exercises release of
// intermediate values and reuse of a value by two readers.
TEST(ExecutorTest, RunsAChainAndReleasesIntermediates) {
  const Json j = {
      {"format", "rml-graph"},
      {"version", 1},
      {"values",
       {TypeJson(DType::kF32, {1, 2}), TypeJson(DType::kF32, {2, 2}), TypeJson(DType::kF32, {2}),
        TypeJson(DType::kF32, {1, 2}), TypeJson(DType::kF32, {1, 2}), TypeJson(DType::kF32, {1, 2}),
        TypeJson(DType::kF32, {1, 2})}},
      {"inputs", {0}},
      {"outputs", {6}},
      {"constants", {{{"value", 1}, {"data", {1, 2, 3, 4}}}, {{"value", 2}, {"data", {-10, 1}}}}},
      {"nodes",
       {{{"op", "matmul"}, {"inputs", {0, 1}}, {"outputs", {3}}},
        {{"op", "add"}, {"inputs", {3, 2}}, {"outputs", {4}}},
        {{"op", "relu"}, {"inputs", {4}}, {"outputs", {5}}},
        {{"op", "add"}, {"inputs", {5, 0}}, {"outputs", {6}}}}}};
  Expected<Executor> e = Build(j);
  ASSERT_TRUE(e.has_value()) << e.status().ToString();
  const Tensor x = Tensor::FromValues(Shape{1, 2}, {1, 1});
  for (int run = 0; run < 2; ++run) {
    Expected<std::vector<Tensor>> out = e->Run({&x, 1});
    ASSERT_TRUE(out.has_value()) << out.status().ToString();
    // x W = [4, 6]; + b = [-6, 7]; relu = [0, 7]; + x = [1, 8].
    ExpectTensorNear((*out)[0], Tensor::FromValues(Shape{1, 2}, {1, 8}));
  }
}

TEST(ExecutorTest, InferTypesReturnsEveryValue) {
  const Tensor x = Sample({2, 3});
  Expected<Graph> g = ParseGraph(OneOpJson("exp", {x}, DType::kF32, x.shape()).dump(), nullptr);
  ASSERT_TRUE(g.has_value());
  Expected<std::vector<ValueInfo>> types = InferTypes(*g);
  ASSERT_TRUE(types.has_value()) << types.status().ToString();
  ASSERT_EQ(types->size(), 2u);
  EXPECT_EQ((*types)[1].shape, (Shape{2, 3}));
}

struct CreateErrorCase {
  const char* name;
  std::function<Json()> graph;
  StatusCode code;
};

class CreateErrorTest : public testing::TestWithParam<CreateErrorCase> {};

TEST_P(CreateErrorTest, Rejects) {
  const Expected<Executor> e = Build(GetParam().graph());
  ASSERT_FALSE(e.has_value());
  EXPECT_EQ(e.status().code(), GetParam().code) << e.status().ToString();
}

INSTANTIATE_TEST_SUITE_P(
    Cases, CreateErrorTest,
    testing::Values(
        CreateErrorCase{"UnknownOp",
                        [] { return OneOpJson("frobnicate", {Sample({2})}, DType::kF32, {2}); },
                        StatusCode::kUnsupported},
        CreateErrorCase{"RecordedShapeDisagrees",
                        [] { return OneOpJson("exp", {Sample({2})}, DType::kF32, {3}); },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{"RecordedDTypeDisagrees",
                        [] { return OneOpJson("exp", {Sample({2})}, DType::kI32, {2}); },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{"WrongArity",
                        [] { return OneOpJson("add", {Sample({2})}, DType::kF32, {2}); },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{
            "I32IntoMath",
            [] { return OneOpJson("exp", {Tensor::Zeros({2}, DType::kI32)}, DType::kF32, {2}); },
            StatusCode::kInvalidArgument},
        CreateErrorCase{
            "NoBroadcast",
            [] { return OneOpJson("add", {Sample({2}), Sample({3})}, DType::kF32, {3}); },
            StatusCode::kInvalidArgument},
        CreateErrorCase{"MissingAttr",
                        [] { return OneOpJson("softmax", {Sample({2})}, DType::kF32, {2}); },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{
            "AxisOutOfRange",
            [] { return OneOpJson("softmax", {Sample({2})}, DType::kF32, {2}, {{"axis", 1}}); },
            StatusCode::kInvalidArgument},
        CreateErrorCase{"DuplicateReduceAxis",
                        [] {
                          return OneOpJson("reduce_sum", {Sample({2, 2})}, DType::kF32, {},
                                           {{"axes", {0, -2}}});
                        },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{"MatMulInnerMismatch",
                        [] {
                          return OneOpJson("matmul", {Sample({2, 3}), Sample({2, 3})}, DType::kF32,
                                           {2, 3});
                        },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{"BadPerm",
                        [] {
                          return OneOpJson("transpose", {Sample({2, 3})}, DType::kF32, {2, 3},
                                           {{"perm", {0, 0}}});
                        },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{"ReshapeCountDiffers",
                        [] {
                          return OneOpJson("reshape", {Sample({2, 3})}, DType::kF32, {4},
                                           {{"shape", {4}}});
                        },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{
            "SqueezeNonUnitAxis",
            [] { return OneOpJson("squeeze", {Sample({2, 3})}, DType::kF32, {3}, {{"axis", 0}}); },
            StatusCode::kInvalidArgument},
        CreateErrorCase{"ZeroSliceStep",
                        [] {
                          return OneOpJson(
                              "slice", {Sample({4})}, DType::kF32, {4},
                              {{"axes", {0}}, {"starts", {0}}, {"ends", {4}}, {"steps", {0}}});
                        },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{"ConvChannelMismatch",
                        [] {
                          return OneOpJson("conv2d", {Sample({1, 2, 4, 4}), Sample({1, 3, 3, 3})},
                                           DType::kF32, {1, 1, 2, 2});
                        },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{"LayerNormWeightWithoutBias",
                        [] {
                          return OneOpJson("layer_norm", {Sample({2, 3}), Sample({3})}, DType::kF32,
                                           {2, 3}, {{"eps", 1e-5}});
                        },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{"SdpaKeyWidthMismatch",
                        [] {
                          return OneOpJson("sdpa", {Sample({2, 4}), Sample({3, 5}), Sample({3, 4})},
                                           DType::kF32, {2, 4});
                        },
                        StatusCode::kInvalidArgument},
        CreateErrorCase{"ConcatOffAxisMismatch",
                        [] {
                          return OneOpJson("concat", {Sample({2, 2}), Sample({3, 1})}, DType::kF32,
                                           {2, 3}, {{"axis", 1}});
                        },
                        StatusCode::kInvalidArgument}),
    [](const testing::TestParamInfo<CreateErrorCase>& p) { return std::string(p.param.name); });

// A graph whose one node is top_k with both outputs as graph outputs.
Json TopKJson(const Shape& in, std::int64_t k) {
  std::vector<std::int64_t> dims(in.dims().begin(), in.dims().end());
  dims.back() = k;
  const Shape out{std::span<const std::int64_t>(dims)};
  return {
      {"format", "rml-graph"},
      {"version", 1},
      {"values",
       {TypeJson(DType::kF32, in), TypeJson(DType::kF32, out), TypeJson(DType::kI32, out)}},
      {"inputs", {0}},
      {"outputs", {1, 2}},
      {"nodes", {{{"op", "top_k"}, {"inputs", {0}}, {"outputs", {1, 2}}, {"attrs", {{"k", k}}}}}}};
}

TEST(ExecutorTest, TopKMatchesAStableSort) {
  // Few distinct values, so ties are common.
  Tensor x = Tensor::Empty({3, 7});
  for (std::int64_t i = 0; i < x.numel(); ++i) {
    x.data<float>()[i] = static_cast<float>((i * 5) % 4);
  }
  for (std::int64_t k : {0, 1, 3, 7}) {
    Expected<Executor> e = Build(TopKJson(x.shape(), k));
    ASSERT_TRUE(e.has_value()) << e.status().ToString();
    Expected<std::vector<Tensor>> out = e->Run({&x, 1});
    ASSERT_TRUE(out.has_value()) << out.status().ToString();
    for (std::int64_t r = 0; r < 3; ++r) {
      std::vector<std::int32_t> order(7);
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
        return x.At<float>({r, a}) > x.At<float>({r, b});
      });
      for (std::int64_t i = 0; i < k; ++i) {
        const std::int32_t j = order[static_cast<std::size_t>(i)];
        EXPECT_EQ((*out)[1].At<std::int32_t>({r, i}), j) << "k " << k << " row " << r;
        EXPECT_FLOAT_EQ((*out)[0].At<float>({r, i}), x.At<float>({r, j}));
      }
    }
  }
}

TEST(ExecutorTest, TopKRejectsKLargerThanTheAxis) {
  EXPECT_FALSE(Build(TopKJson(Shape{2, 3}, 4)).has_value());
}

TEST(ExecutorTest, RejectsANodeListingTheWrongNumberOfOutputs) {
  const Json j = {
      {"format", "rml-graph"},
      {"version", 1},
      {"values",
       {TypeJson(DType::kF32, {2}), TypeJson(DType::kF32, {2}), TypeJson(DType::kF32, {2})}},
      {"inputs", {0}},
      {"outputs", {1}},
      {"nodes", {{{"op", "exp"}, {"inputs", {0}}, {"outputs", {1, 2}}}}}};
  const Expected<Executor> e = Build(j);
  ASSERT_FALSE(e.has_value());
  EXPECT_NE(e.status().message().find("produces 1 outputs, the node lists 2"), std::string::npos)
      << e.status().message();
}

// Each of these once aborted, read out of bounds or threw instead of returning
// an error.
TEST(ExecutorTest, RejectsHostileNodes) {
  const Tensor scalar = Tensor::Scalar(1);
  const Tensor one = Tensor::Zeros(Shape{1});
  const Tensor wide = Tensor::Zeros(Shape{1, 1, 1, 1, 1, 1, 1, 1});
  const Tensor image = Tensor::Zeros(Shape{1, 1, 4, 4});
  const Tensor filter = Tensor::Zeros(Shape{1, 1, 3, 3});
  const Json nine = {1, 1, 1, 1, 1, 1, 1, 1, 1};
  const std::int64_t huge = std::int64_t{1} << 62;
  const std::int64_t large = std::int64_t{1} << 40;
  struct Case {
    std::string op;
    std::vector<Tensor> inputs;
    Json attrs;
  };
  const std::vector<Case> cases = {
      {"reshape", {one}, {{"shape", nine}}},
      {"broadcast_to", {one}, {{"shape", nine}}},
      {"broadcast_to", {one}, {{"shape", {-1}}}},
      {"iota", {}, {{"shape", nine}, {"dtype", "f32"}}},
      {"iota", {}, {{"shape", {large, large}}, {"dtype", "f32"}}},
      {"unsqueeze", {wide}, {{"axis", 0}}},
      {"slice", {scalar}, {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}, {"steps", {1}}}},
      {"reduce_sum", {scalar}, {{"axes", {0}}}},
      {"conv2d", {image, filter}, {{"stride", huge}}},
      {"conv2d", {image, filter}, {{"padding", huge}}},
      {"conv2d", {Tensor::Zeros(Shape{1, 0, 4, 4}), Tensor::Zeros(Shape{1, 0, 3, 3})}, {}},
  };
  for (const Case& c : cases) {
    const Json attrs = c.attrs.is_null() ? Json::object() : c.attrs;
    const Expected<Executor> e = Build(OneOpJson(c.op, c.inputs, DType::kF32, Shape{1}, attrs));
    EXPECT_EQ(e.status().code(), StatusCode::kInvalidArgument) << c.op << " " << attrs.dump();
  }
  Json no_outputs = OneOpJson("neg", {one}, DType::kF32, Shape{1});
  no_outputs["nodes"][0]["outputs"] = Json::array();
  no_outputs["outputs"] = {0};
  EXPECT_FALSE(Build(no_outputs).has_value());
  Json no_axes = OneOpJson("reduce_sum", {Tensor::Zeros(Shape{64, 4})}, DType::kF32, Shape{64});
  EXPECT_FALSE(Build(no_axes).has_value());
}

TEST(ExecutorTest, SliceStepMayExceedTheAxis) {
  const Tensor x = Tensor::FromValues(Shape{3}, {1, 2, 3});
  const std::int64_t step = std::numeric_limits<std::int64_t>::max();
  ExpectTensorNear(RunOne("slice", {x}, DType::kF32, Shape{1},
                          {{"axes", {0}}, {"starts", {1}}, {"ends", {3}}, {"steps", {step}}}),
                   Tensor::FromValues(Shape{1}, {2}));
}

TEST(ExecutorTest, RunRejectsInputsOfTheWrongType) {
  Expected<Executor> e = Build(OneOpJson("exp", {Sample({2})}, DType::kF32, {2}));
  ASSERT_TRUE(e.has_value());
  const Tensor wrong = Sample({3});
  EXPECT_EQ(e->Run({&wrong, 1}).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(e->Run({}).status().code(), StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace rml::graph

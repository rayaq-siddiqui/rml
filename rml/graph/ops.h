#ifndef RML_GRAPH_OPS_H_
#define RML_GRAPH_OPS_H_

// The rml-graph op set (docs/graph_ir.md): for each op, the checks on its
// arity, attributes and input types, its shape inference, and the kernel that
// runs it on rml's existing ops.

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/graph.h"
#include "rml/graph/kernels.h"
#include "rml/linalg/gemm.h"

namespace rml::graph {

// Inputs arrive in the node's order with the types CompileOp was given, and
// the kernel fills one tensor per output. It fails only on data it cannot
// check ahead of time (an out-of-range gather index).
using Kernel = std::function<Status(std::span<const Tensor> inputs, std::span<Tensor> outputs)>;

struct CompiledOp {
  std::vector<ValueInfo> outputs;  // dtype and shape; names are left empty.
  Kernel kernel;
};

// Validates `node` against the types of its inputs and returns its output
// types and kernel. The node must list as many outputs as the op produces.
// `constants` holds, for each input that is a graph constant, its tensor (else
// null, or the span is empty): a kernel may prepare such an input once, as
// matmul packs a constant weight for its GEMM. Nodes compiled with the same
// `packed` cache share one packed copy of a weight they all read, so a
// recurrence unrolled over many steps keeps a single copy hot in cache.
using PackedWeights = std::map<const Tensor*, std::shared_ptr<const linalg::PackedB>>;
Expected<CompiledOp> CompileOp(const Node& node, std::span<const ValueInfo> inputs,
                               std::span<const Tensor* const> constants = {},
                               PackedWeights* packed = nullptr);

// `w` [k, n] packed for Gemm, from the cache if it is there.
std::shared_ptr<const linalg::PackedB> PackWeight(const Tensor& w, PackedWeights* packed);

// Whether matmul packs the constant weight `w` for a left operand of shape `a`.
bool PacksWeight(const Shape& a, const Tensor& w);

// The kernel of a matmul by a weight that PacksWeight accepts, together with
// what it adds while storing its result. Inputs in order: a; a row [n] if
// `row`; a tensor of the result's rows if `full`; the left operand of a second
// product, by `second`, if that is not null.
struct MatMulAdd {
  const Tensor* weight = nullptr;
  bool row = false;
  bool full = false;
  const Tensor* second = nullptr;
  Shape out_shape;
};
Kernel MatMulAddKernel(const MatMulAdd& op, PackedWeights* packed);

// How an operand of a broadcasting binary op lies against the op's output
// viewed as [rows, last axis]: the whole output shape, a row repeated per row,
// one value per row, or a scalar. Nullopt for any other broadcast.
std::optional<kernels::Operand> FastOperandLayout(const Shape& operand, const Shape& out);

// The row length n at which a broadcast operand holds one value per row of
// `out` viewed as [rows, n]: its leading axes match out's and the rest are 1,
// as [N, C, 1, 1] against [N, C, H, W] (n = H W). Nullopt for a scalar, a
// full-size operand, or any other broadcast.
std::optional<std::int64_t> ColumnSplit(const Shape& operand, const Shape& out);

// How an operand lies against out viewed as [rows, n] with n from ColumnSplit:
// full, a scalar, or one value per row.
std::optional<kernels::Operand> SplitLayout(const Shape& operand, const Shape& out, std::int64_t n);

// Whether `op` names an op in the set.
bool IsKnownOp(std::string_view op);

}  // namespace rml::graph

#endif  // RML_GRAPH_OPS_H_

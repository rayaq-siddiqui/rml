#ifndef RML_GRAPH_OPS_H_
#define RML_GRAPH_OPS_H_

// The rml-graph op set (docs/graph_ir.md): for each op, the checks on its
// arity, attributes and input types, its shape inference, and the kernel that
// runs it on rml's existing ops.

#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/graph.h"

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
Expected<CompiledOp> CompileOp(const Node& node, std::span<const ValueInfo> inputs);

// Whether `op` names an op in the set.
bool IsKnownOp(std::string_view op);

}  // namespace rml::graph

#endif  // RML_GRAPH_OPS_H_

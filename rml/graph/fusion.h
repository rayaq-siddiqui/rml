#ifndef RML_GRAPH_FUSION_H_
#define RML_GRAPH_FUSION_H_

// Elementwise fusion: the kernel-level layer below rml-graph.
//
// A run of consecutive elementwise nodes with one output shape (a GELU
// written out as tanh, pow, mul and add; a layer norm's subtract, scale and
// shift; a bias add followed by an activation) becomes one fused program.
// The program streams the output in row tiles small enough to stay in L1,
// keeps every intermediate in a tile buffer, and writes only the final value.
// That removes the intermediate tensors and all but one pass over memory,
// whichever framework the graph came from.
//
// Members share their element count and last dimension, so a reshape that
// keeps the rows ([B * S, D] to [B, S, D]) joins the group as a copy.
// Members need not depend on each other: an LSTM cell's four gate activations
// and its state update form one group, and every member read outside the
// group (the cell state and the hidden state) becomes one of its outputs.
// A concat of the group's results that follows it joins too: its parts are
// written straight into place.
// Inputs that are row-strided views, such as the gate slices of one matmul
// result, are read in place.

#include <cstdint>
#include <string>
#include <vector>

#include "rml/core/shape.h"
#include "rml/graph/graph.h"
#include "rml/graph/kernels.h"
#include "rml/graph/ops.h"

namespace rml::graph {

struct FusedOperand {
  enum class Kind { kStep, kInput };
  Kind kind = Kind::kInput;
  int index = 0;  // A step of the program, or an entry of FusedGroup::inputs.
  kernels::Operand layout = kernels::Operand::kFull;  // For inputs.
};

struct FusedStep {
  bool unary = true;
  bool copy = false;  // pow with exponent 1: the operand unchanged.
  kernels::Unary unary_op = kernels::Unary::kNeg;
  kernels::Binary binary_op = kernels::Binary::kAdd;
  FusedOperand a;
  FusedOperand b;   // Binary only.
  int output = -1;  // Index into FusedGroup::targets, or -1 for a tile buffer.
};

// Where a step's result goes: row r at `offset` + r * `row_stride` floats of an
// output, or as a dense tensor of the group's shape if row_stride is 0.
struct FusedTarget {
  int output = 0;  // Index into FusedGroup::outputs.
  std::int64_t offset = 0;
  std::int64_t row_stride = 0;
};

struct FusedGroup {
  std::vector<int> nodes;    // Graph nodes covered, in order.
  std::vector<int> inputs;   // Value ids read from outside the group.
  std::vector<int> outputs;  // Values read outside the group, in step order.
  std::vector<FusedTarget> targets;
  std::vector<Shape> output_shapes;
  Shape shape;  // Shape of every step's result, without leading 1s.
  std::vector<FusedStep> program;

  std::string Label(const Graph& graph) const;  // "fused(mul,add,tanh)"
};

// Moves every slice, squeeze and unsqueeze to just after the node that makes its
// input. They only make views, so they cost nothing early, and out of the way
// they no longer separate elementwise nodes: a recurrence unrolled over the
// slices of its input sequence becomes one run.
void HoistViews(Graph* graph);

// Groups of two or more consecutive fusible nodes of one shape. `types` holds
// every value's dtype and shape.
std::vector<FusedGroup> FindFusionGroups(const Graph& graph, const std::vector<ValueInfo>& types);

// The kernel that evaluates a group: inputs follow group.inputs, outputs
// follow group.outputs.
Kernel MakeFusedKernel(const FusedGroup& group);

}  // namespace rml::graph

#endif  // RML_GRAPH_FUSION_H_

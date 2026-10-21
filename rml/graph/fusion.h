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
  FusedOperand b;  // Binary only.
};

struct FusedGroup {
  std::vector<int> nodes;   // Graph nodes covered, in order.
  std::vector<int> inputs;  // Value ids read from outside the group.
  int output = -1;          // The one value the group produces.
  Shape shape;              // Shape of every step's result.
  std::vector<FusedStep> program;

  std::string Label(const Graph& graph) const;  // "fused(mul,add,tanh)"
};

// Groups of two or more consecutive fusible nodes whose intermediates are
// read only inside the group. `types` holds every value's dtype and shape.
std::vector<FusedGroup> FindFusionGroups(const Graph& graph, const std::vector<ValueInfo>& types);

// The kernel that evaluates a group: inputs follow group.inputs, one output.
Kernel MakeFusedKernel(const FusedGroup& group);

}  // namespace rml::graph

#endif  // RML_GRAPH_FUSION_H_

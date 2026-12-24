#ifndef RML_GRAPH_CELL_FUSION_H_
#define RML_GRAPH_CELL_FUSION_H_

// Fusing a matrix product with the elementwise group that consumes it.
//
// A recurrent cell multiplies the state by one wide weight and slices the
// result into gates, [rows, G H] into G times [rows, H]; a fused group turns
// the gates into the next state. Run one after the other, the product costs a
// parallel loop of its own and leaves each gate on the core that computed it,
// so the group reads almost everything from other cores' caches. A cell runs
// both in one loop over ranges of hidden units: a task computes its units of
// all the gates into a buffer that stays in its cache and then their part of
// the group. Only the state crosses cores.

#include <cstddef>
#include <map>
#include <utility>
#include <vector>

#include "rml/graph/fusion.h"
#include "rml/graph/graph.h"
#include "rml/graph/ops.h"

namespace rml::graph {

struct Cell {
  const FusedGroup* group = nullptr;
  std::size_t product = 0;                            // Its node.
  std::vector<std::size_t> slices;                    // Nodes between the two.
  std::map<std::size_t, std::int64_t> first_columns;  // Per group input that is a slice.
  std::vector<int> inputs;  // The product's, then the group's that are not slices.
};

// The cells among `groups`, whose products are kMatMulAdd nodes. `types` and
// `pinned` are per value.
std::vector<Cell> FindCells(const Graph& graph, const std::vector<ValueInfo>& types,
                            const std::vector<bool>& pinned, const std::vector<FusedGroup>& groups);

// The kernel of a cell: inputs follow cell.inputs, outputs the group's.
Kernel MakeCellKernel(const Cell& cell, const MatMulAdd& product, PackedWeights* packed);

}  // namespace rml::graph

#endif  // RML_GRAPH_CELL_FUSION_H_

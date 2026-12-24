#ifndef RML_GRAPH_MATMUL_FUSION_H_
#define RML_GRAPH_MATMUL_FUSION_H_

#include <vector>

#include "rml/graph/graph.h"

namespace rml::graph {

// The internal op FuseMatMuls makes: MatMulAdd in ops.h. The attributes
// "weight" and "second" are constants' ids, "row" and "full" say which addends
// are inputs, and "nodes" counts the nodes covered.
inline constexpr char kMatMulAdd[] = "matmul+add";

// Rewrites products by packed constant weights so that their results are
// stored once: the adds that follow one are made as it is stored, and a
// projection of a whole sequence that a recurrence reads step by step moves
// into the steps. `types` and `pinned` (values that must exist: outputs and
// constants) are per value; new values are appended to them and to `graph`.
void FuseMatMuls(Graph* graph, std::vector<ValueInfo>* types, std::vector<bool>* pinned);

}  // namespace rml::graph

#endif  // RML_GRAPH_MATMUL_FUSION_H_

#ifndef RML_GRAPH_SIMPLIFY_H_
#define RML_GRAPH_SIMPLIFY_H_

#include <vector>

#include "rml/graph/graph.h"

namespace rml::graph {

// Reads a slice of a concat straight from the part it covers, also through a
// transpose between the two, and drops every node whose result is then unused.
// A recurrent layer that returns only its last state is exported as that slice
// of all its states, whose concat is a copy of the whole sequence. `types` holds
// every value's dtype and shape.
void SelectFromConcats(Graph* graph, const std::vector<ValueInfo>& types);

// Steps [B, D] stacked as [T, B, D] and then transposed to [B, T, D] are
// concatenated to [B, T * D] instead, which a fused recurrence writes in place.
// Adds values to `graph` and `types`.
void StackSideBySide(Graph* graph, std::vector<ValueInfo>* types);

}  // namespace rml::graph

#endif  // RML_GRAPH_SIMPLIFY_H_

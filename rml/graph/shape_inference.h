#ifndef RML_GRAPH_SHAPE_INFERENCE_H_
#define RML_GRAPH_SHAPE_INFERENCE_H_

// Static dtype and shape propagation through an rml-graph.

#include <vector>

#include "rml/core/status.h"
#include "rml/graph/graph.h"

namespace rml::graph {

// The type of every value, inferred node by node from the graph inputs and
// constants with each op's rules (rml/graph/ops.h). Fails on the first node
// whose op, arity or attributes are invalid for its inputs, or whose inferred
// output disagrees with the type the exporter recorded. Names are kept.
Expected<std::vector<ValueInfo>> InferTypes(const Graph& graph);

}  // namespace rml::graph

#endif  // RML_GRAPH_SHAPE_INFERENCE_H_

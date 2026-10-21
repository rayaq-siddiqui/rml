#include "rml/graph/shape_inference.h"

#include <cstddef>
#include <string>
#include <vector>

#include "rml/core/status.h"
#include "rml/graph/graph.h"
#include "rml/graph/ops.h"

namespace rml::graph {

Expected<std::vector<ValueInfo>> InferTypes(const Graph& graph) {
  std::vector<ValueInfo> types = graph.values;
  std::vector<ValueInfo> in;
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    const Node& node = graph.nodes[n];
    in.clear();
    for (int id : node.inputs) in.push_back(types[static_cast<std::size_t>(id)]);
    Expected<CompiledOp> op = CompileOp(node, in);
    if (!op) {
      return Status(op.status().code(), "node " + std::to_string(n) + ": " + op.status().message());
    }
    for (std::size_t i = 0; i < node.outputs.size(); ++i) {
      const ValueInfo& got = op->outputs[i];
      const ValueInfo& out = types[static_cast<std::size_t>(node.outputs[i])];
      if (got.dtype != out.dtype || got.shape != out.shape) {
        return InvalidArgumentError("node " + std::to_string(n) + " (" + node.op + ") produces " +
                                    TypeString(got.dtype, got.shape) + " but " + out.name +
                                    " is recorded as " + TypeString(out.dtype, out.shape));
      }
    }
  }
  return types;
}

}  // namespace rml::graph

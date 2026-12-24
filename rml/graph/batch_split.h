#ifndef RML_GRAPH_BATCH_SPLIT_H_
#define RML_GRAPH_BATCH_SPLIT_H_

// Rewrites a graph exported at batch B into the same graph at batch B / parts,
// when every example of the batch is computed independently.
//
// Running the parts on separate threads replaces a fork and join per op with
// one per run, and keeps each part's activations in its own core's cache.
//
// The proof goes value by value. A value is "split along axis a" when that
// dimension is B * m and example b owns the block [b m, (b + 1) m) of it (m > 1
// after a reshape merges the batch with, say, the sequence). Every graph input
// starts split along axis 0, and each op must map split inputs to a split
// output: the same op on one part's blocks gives that part's block of the
// result. An op that mixes examples, or that the pass does not know, stops it.

#include <cstdint>
#include <optional>

#include "rml/graph/graph.h"

namespace rml::graph {

// The batch size: dimension 0 of the first input, or 1 when the inputs do not
// share it.
std::int64_t BatchSize(const Graph& graph);

// The graph for 1 / parts of the batch, with every input and output cut along
// axis 0; nothing if the batch is not divisible by `parts` or its examples are
// not provably independent.
std::optional<Graph> SplitBatch(const Graph& graph, std::int64_t parts);

}  // namespace rml::graph

#endif  // RML_GRAPH_BATCH_SPLIT_H_

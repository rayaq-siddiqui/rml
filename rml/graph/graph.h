#ifndef RML_GRAPH_GRAPH_H_
#define RML_GRAPH_GRAPH_H_

// A model exported from PyTorch, JAX or TensorFlow as a flat list of ops: the
// rml-graph format described in docs/graph_ir.md.
// https://rayaq.ca/ml-models/computation-graphs
//
// Loading checks the structure (every value defined once, before it is read,
// constants matching their recorded type). Op semantics and shapes are checked
// when an Executor is built from the graph.

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/safetensors.h"

namespace rml::graph {

using Json = nlohmann::json;

// The most elements a value may have: far above what fits in memory, and low
// enough that sizes and strides of a hostile graph cannot overflow.
inline constexpr std::int64_t kMaxElements = std::int64_t{1} << 40;

struct ValueInfo {
  std::string name;
  DType dtype = DType::kF32;
  Shape shape;
};

// "f32 [2, 3]", for error messages.
std::string TypeString(DType dtype, const Shape& shape);

struct Node {
  std::string op;
  std::vector<int> inputs;
  std::vector<int> outputs;
  Json attrs = Json::object();
};

struct Graph {
  std::string producer;
  std::vector<ValueInfo> values;  // Indexed by value id.
  std::vector<int> inputs;
  std::vector<int> outputs;
  std::vector<std::pair<int, Tensor>> constants;
  std::vector<Node> nodes;  // Topological order.
};

// `weights` may be null when no constant names a stored tensor.
Expected<Graph> ParseGraph(std::string_view json_text, const io::SafetensorsReader* weights);

// Reads `<stem>.json` and maps `<stem>.safetensors` when it exists.
Expected<Graph> LoadGraph(const std::string& stem);

}  // namespace rml::graph

#endif  // RML_GRAPH_GRAPH_H_

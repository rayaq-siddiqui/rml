#include "rml/graph/graph.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/json_depth.h"
#include "rml/io/safetensors.h"

namespace rml::graph {
namespace {

std::optional<DType> ParseGraphDType(const Json& j) {
  if (!j.is_string()) return std::nullopt;
  const std::string& s = j.get_ref<const std::string&>();
  if (s == "f32") return DType::kF32;
  if (s == "i32") return DType::kI32;
  return std::nullopt;
}

std::optional<Shape> ParseShape(const Json& j) {
  if (!j.is_array() || j.size() > static_cast<std::size_t>(Shape::kMaxRank)) return std::nullopt;
  std::vector<std::int64_t> dims;
  std::int64_t extent = 1;  // The element count, but counting a zero dimension as one.
  for (const Json& d : j) {
    if (!d.is_number_integer()) return std::nullopt;
    const std::int64_t dim = d.get<std::int64_t>();
    const std::int64_t step = std::max<std::int64_t>(dim, 1);
    if (dim < 0 || extent > kMaxElements / step) return std::nullopt;
    extent *= step;
    dims.push_back(dim);
  }
  return Shape(std::span<const std::int64_t>(dims));
}

Expected<std::vector<int>> ParseIds(const Json& j, int num_values, const std::string& what) {
  if (!j.is_array()) return InvalidArgumentError(what + " must be an array of value ids");
  std::vector<int> ids;
  for (const Json& id : j) {
    if (!id.is_number_integer() || id.get<std::int64_t>() < 0 ||
        id.get<std::int64_t>() >= num_values) {
      return InvalidArgumentError(what + " holds an id outside [0, " + std::to_string(num_values) +
                                  ")");
    }
    ids.push_back(id.get<int>());
  }
  return ids;
}

Expected<Tensor> InlineConstant(const Json& data, const ValueInfo& info) {
  if (!data.is_array() || static_cast<std::int64_t>(data.size()) != info.shape.NumElements()) {
    return InvalidArgumentError("constant " + info.name + ": data needs " +
                                std::to_string(info.shape.NumElements()) + " numbers");
  }
  Tensor t = Tensor::Empty(info.shape, info.dtype);
  std::size_t i = 0;
  for (const Json& v : data) {
    if (!v.is_number()) return InvalidArgumentError("constant " + info.name + ": non-number data");
    if (info.dtype == DType::kF32) {
      t.data<float>()[i] = v.get<float>();
    } else {
      if (!v.is_number_integer()) {
        return InvalidArgumentError("constant " + info.name + ": i32 data must be integers");
      }
      t.data<std::int32_t>()[i] = v.get<std::int32_t>();
    }
    ++i;
  }
  return t;
}

}  // namespace

std::string TypeString(DType dtype, const Shape& shape) {
  return std::string(DTypeName(dtype)) + " " + shape.ToString();
}

Expected<Graph> ParseGraph(std::string_view json_text, const io::SafetensorsReader* weights) {
  if (!io::JsonDepthWithin(json_text)) return InvalidArgumentError("graph is nested too deeply");
  const Json root = Json::parse(json_text, /*cb=*/nullptr, /*allow_exceptions=*/false);
  if (root.is_discarded() || !root.is_object()) {
    return InvalidArgumentError("graph is not a JSON object");
  }
  if (!root.contains("format") || root["format"] != "rml-graph") {
    return InvalidArgumentError("graph format is not rml-graph");
  }
  if (!root.contains("version") || root["version"] != 1) {
    return UnsupportedError("only rml-graph version 1 is supported");
  }
  for (const char* key : {"values", "inputs", "outputs", "nodes"}) {
    if (!root.contains(key) || !root[key].is_array()) {
      return InvalidArgumentError(std::string("graph needs a \"") + key + "\" array");
    }
  }

  Graph g;
  if (root.contains("producer") && root["producer"].is_string()) {
    g.producer = root["producer"].get<std::string>();
  }
  for (const Json& v : root["values"]) {
    const std::string id = std::to_string(g.values.size());
    if (!v.is_object()) return InvalidArgumentError("value " + id + " is not an object");
    ValueInfo info;
    info.name =
        v.contains("name") && v["name"].is_string() ? v["name"].get<std::string>() : "v" + id;
    const std::optional<DType> dtype =
        v.contains("dtype") ? ParseGraphDType(v["dtype"]) : std::nullopt;
    if (!dtype) return InvalidArgumentError("value " + info.name + ": dtype must be f32 or i32");
    const std::optional<Shape> shape = v.contains("shape") ? ParseShape(v["shape"]) : std::nullopt;
    if (!shape) return InvalidArgumentError("value " + info.name + ": bad shape");
    info.dtype = *dtype;
    info.shape = *shape;
    g.values.push_back(std::move(info));
  }
  const int num_values = static_cast<int>(g.values.size());
  std::vector<bool> defined(g.values.size(), false);
  const auto define = [&](int id, const std::string& by) -> Status {
    if (defined[static_cast<std::size_t>(id)]) {
      return InvalidArgumentError("value " + g.values[static_cast<std::size_t>(id)].name +
                                  " is defined twice (again by " + by + ")");
    }
    defined[static_cast<std::size_t>(id)] = true;
    return OkStatus();
  };

  RML_ASSIGN_OR_RETURN(g.inputs, ParseIds(root["inputs"], num_values, "inputs"));
  for (int id : g.inputs) RML_RETURN_IF_ERROR(define(id, "inputs"));

  const Json empty = Json::array();
  const Json& constants = root.contains("constants") ? root["constants"] : empty;
  if (!constants.is_array()) return InvalidArgumentError("constants must be an array");
  for (const Json& c : constants) {
    if (!c.is_object() || !c.contains("value") || !c["value"].is_number_integer() ||
        c["value"].get<std::int64_t>() < 0 || c["value"].get<std::int64_t>() >= num_values) {
      return InvalidArgumentError("constant needs a valid \"value\" id");
    }
    const int id = c["value"].get<int>();
    const ValueInfo& info = g.values[static_cast<std::size_t>(id)];
    RML_RETURN_IF_ERROR(define(id, "constants"));
    Tensor t;
    if (c.contains("tensor") && c["tensor"].is_string()) {
      const std::string name = c["tensor"].get<std::string>();
      if (weights == nullptr) {
        return InvalidArgumentError("constant " + info.name + " names tensor " + name +
                                    " but there is no weights file");
      }
      RML_ASSIGN_OR_RETURN(t, weights->Get(name));
    } else if (c.contains("data")) {
      RML_ASSIGN_OR_RETURN(t, InlineConstant(c["data"], info));
    } else {
      return InvalidArgumentError("constant " + info.name + " needs \"tensor\" or \"data\"");
    }
    if (t.dtype() != info.dtype || t.shape() != info.shape) {
      return InvalidArgumentError("constant " + info.name + " is " +
                                  TypeString(t.dtype(), t.shape()) + ", recorded as " +
                                  TypeString(info.dtype, info.shape));
    }
    g.constants.emplace_back(id, std::move(t));
  }

  for (const Json& n : root["nodes"]) {
    const std::string where = "node " + std::to_string(g.nodes.size());
    if (!n.is_object() || !n.contains("op") || !n["op"].is_string()) {
      return InvalidArgumentError(where + " needs an \"op\" string");
    }
    Node node;
    node.op = n["op"].get<std::string>();
    if (!n.contains("inputs") || !n.contains("outputs")) {
      return InvalidArgumentError(where + " (" + node.op + ") needs inputs and outputs");
    }
    RML_ASSIGN_OR_RETURN(node.inputs, ParseIds(n["inputs"], num_values, where + " inputs"));
    RML_ASSIGN_OR_RETURN(node.outputs, ParseIds(n["outputs"], num_values, where + " outputs"));
    for (int id : node.inputs) {
      if (!defined[static_cast<std::size_t>(id)]) {
        return InvalidArgumentError(where + " (" + node.op + ") reads " +
                                    g.values[static_cast<std::size_t>(id)].name +
                                    " before it is defined");
      }
    }
    for (int id : node.outputs) RML_RETURN_IF_ERROR(define(id, where + " (" + node.op + ")"));
    if (n.contains("attrs")) {
      if (!n["attrs"].is_object()) return InvalidArgumentError(where + " attrs must be an object");
      node.attrs = n["attrs"];
    }
    g.nodes.push_back(std::move(node));
  }

  RML_ASSIGN_OR_RETURN(g.outputs, ParseIds(root["outputs"], num_values, "outputs"));
  for (int id : g.outputs) {
    if (!defined[static_cast<std::size_t>(id)]) {
      return InvalidArgumentError("output " + g.values[static_cast<std::size_t>(id)].name +
                                  " is never defined");
    }
  }
  return g;
}

Expected<Graph> LoadGraph(const std::string& stem) {
  const std::string json_path = stem + ".json";
  std::ifstream in(json_path, std::ios::binary);
  if (!in) return IoError("cannot open " + json_path);
  std::stringstream text;
  text << in.rdbuf();
  if (!in && !in.eof()) return IoError("failed reading " + json_path);

  const std::string weights_path = stem + ".safetensors";
  std::error_code ec;
  std::optional<io::SafetensorsReader> weights;
  if (std::filesystem::exists(weights_path, ec)) {
    RML_ASSIGN_OR_RETURN(weights, io::SafetensorsReader::Open(weights_path));
  }
  Expected<Graph> g = ParseGraph(text.str(), weights ? &*weights : nullptr);
  if (!g) return Status(g.status().code(), json_path + ": " + g.status().message());
  return g;
}

}  // namespace rml::graph

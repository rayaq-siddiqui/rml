#include "rml/io/safetensors_model.h"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/safetensors.h"

namespace rml::io {
namespace {

namespace fs = std::filesystem;

constexpr char kIndexName[] = "model.safetensors.index.json";
constexpr char kSingleName[] = "model.safetensors";

// Shard file name for each tensor, from an index's "weight_map".
Expected<std::map<std::string, std::string>> ReadWeightMap(const fs::path& index) {
  std::ifstream file(index);
  if (!file) return IoError("cannot open " + index.string());
  const nlohmann::json json = nlohmann::json::parse(file, nullptr, /*allow_exceptions=*/false);
  if (json.is_discarded() || !json.is_object() || !json.contains("weight_map") ||
      !json["weight_map"].is_object()) {
    return InvalidArgumentError(index.string() + " has no weight_map object");
  }
  std::map<std::string, std::string> weight_map;
  for (const auto& [name, shard] : json["weight_map"].items()) {
    if (!shard.is_string())
      return InvalidArgumentError("weight_map entry is not a string: " + name);
    const std::string file_name = shard.get<std::string>();
    if (fs::path(file_name).has_parent_path()) {
      return InvalidArgumentError("shard is not a plain file name: " + file_name);
    }
    weight_map[name] = file_name;
  }
  return weight_map;
}

}  // namespace

Expected<SafetensorsModel> SafetensorsModel::Open(const std::string& path) {
  fs::path target(path);
  std::error_code error;
  if (fs::is_directory(target, error)) {
    target = fs::exists(target / kIndexName, error) ? target / kIndexName : target / kSingleName;
  }
  SafetensorsModel model;
  if (target.extension() != ".json") {
    RML_ASSIGN_OR_RETURN(SafetensorsReader reader, SafetensorsReader::Open(target.string()));
    for (const std::string& name : reader.names()) model.shard_of_[name] = 0;
    model.shards_.push_back(std::move(reader));
    return model;
  }

  RML_ASSIGN_OR_RETURN(auto weight_map, ReadWeightMap(target));
  std::map<std::string, std::size_t> shard_index;
  for (const auto& [name, file_name] : weight_map) {
    auto [it, inserted] = shard_index.try_emplace(file_name, model.shards_.size());
    if (inserted) {
      RML_ASSIGN_OR_RETURN(SafetensorsReader reader,
                           SafetensorsReader::Open((target.parent_path() / file_name).string()));
      model.shards_.push_back(std::move(reader));
    }
    if (!model.shards_[it->second].Contains(name)) {
      return InvalidArgumentError(file_name + " does not hold " + name);
    }
    model.shard_of_[name] = it->second;
  }
  return model;
}

std::vector<std::string> SafetensorsModel::names() const {
  std::vector<std::string> names;
  names.reserve(shard_of_.size());
  for (const auto& entry : shard_of_) names.push_back(entry.first);
  return names;
}

Expected<Tensor> SafetensorsModel::Get(const std::string& name) const {
  const auto it = shard_of_.find(name);
  if (it == shard_of_.end()) return NotFoundError("no tensor named " + name);
  return shards_[it->second].Get(name);
}

}  // namespace rml::io

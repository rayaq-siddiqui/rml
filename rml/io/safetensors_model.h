#ifndef RML_IO_SAFETENSORS_MODEL_H_
#define RML_IO_SAFETENSORS_MODEL_H_

// A Hugging Face checkpoint stored as one or more safetensors shards.
// https://rayaq.ca/ml-models/checkpointing
//
// Large checkpoints split their tensors across files such as
// model-00001-of-00004.safetensors, with model.safetensors.index.json mapping
// each tensor name to its shard under "weight_map". Every shard is mapped,
// not read, so opening an 8B-parameter model costs only the headers.

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/safetensors.h"

namespace rml::io {

class SafetensorsModel {
 public:
  // `path` is a .safetensors file, an index .json, or a directory holding
  // model.safetensors.index.json or model.safetensors.
  static Expected<SafetensorsModel> Open(const std::string& path);

  // Every tensor name, sorted.
  std::vector<std::string> names() const;
  std::size_t num_shards() const { return shards_.size(); }
  bool Contains(const std::string& name) const { return shard_of_.contains(name); }
  // A read-only view onto the mapped shard.
  Expected<Tensor> Get(const std::string& name) const;

 private:
  std::vector<SafetensorsReader> shards_;
  std::map<std::string, std::size_t> shard_of_;
};

}  // namespace rml::io

#endif  // RML_IO_SAFETENSORS_MODEL_H_

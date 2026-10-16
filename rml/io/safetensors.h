#ifndef RML_IO_SAFETENSORS_H_
#define RML_IO_SAFETENSORS_H_

// The safetensors format: an 8-byte little-endian header length, a JSON
// header mapping each tensor name to {dtype, shape, data_offsets}, then the
// raw little-endian tensor bytes. An optional "__metadata__" entry holds
// string pairs.
// https://rayaq.ca/ml-models/checkpointing
//
// Reading maps the file and returns tensors that view the mapping directly:
// no tensor bytes are copied, and each tensor keeps the mapping alive.

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/mapped_file.h"

namespace rml::io {

using NamedTensors = std::vector<std::pair<std::string, Tensor>>;
using Metadata = std::map<std::string, std::string>;

// Writes `tensors` (any non-quantized dtype, any layout) in the given order.
Status WriteSafetensors(const std::string& path, const NamedTensors& tensors,
                        const Metadata& metadata = {});

class SafetensorsReader {
 public:
  static Expected<SafetensorsReader> Open(const std::string& path);

  // Tensor names in file order.
  const std::vector<std::string>& names() const { return names_; }
  const Metadata& metadata() const { return metadata_; }
  bool Contains(const std::string& name) const { return entries_.contains(name); }

  // A view onto the mapped bytes. Its data must not be written: the mapping
  // is read-only.
  Expected<Tensor> Get(const std::string& name) const;
  Expected<NamedTensors> GetAll() const;

 private:
  struct Entry {
    DType dtype;
    Shape shape;
    std::uint64_t begin;
    std::uint64_t end;
  };

  std::shared_ptr<const MappedFile> file_;
  std::uint64_t data_start_ = 0;
  std::vector<std::string> names_;
  std::map<std::string, Entry> entries_;
  Metadata metadata_;
};

}  // namespace rml::io

#endif  // RML_IO_SAFETENSORS_H_

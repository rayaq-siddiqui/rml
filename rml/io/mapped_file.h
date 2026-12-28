#ifndef RML_IO_MAPPED_FILE_H_
#define RML_IO_MAPPED_FILE_H_

// A read-only memory map of a whole file.
//
// Weights are mapped, never read into the heap: the OS pages them in on first
// touch and can drop clean pages under memory pressure, so a model larger than
// the free RAM still loads, and loading costs nothing until a tensor is used.

#include <atomic>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <utility>

#include "rml/core/status.h"

namespace rml::io {

class MappedFile {
 public:
  // Shared so tensors viewing the mapping can keep it alive.
  static Expected<std::shared_ptr<const MappedFile>> Open(const std::string& path);

  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const std::byte* data() const { return data_; }
  std::size_t size() const { return size_; }
  std::span<const std::byte> bytes() const { return {data_, size_}; }
  // Maps every page that is in memory or can be read into it, up front: as
  // many page faults one at a time cost a large model's first pass a third of
  // its time. Starts at `next`, which threads may share to split the work and
  // which ends it for all of them when set to size(). Does nothing where the
  // kernel cannot (before Linux 5.14).
  void Populate(std::atomic<std::size_t>& next) const;
  const std::string& path() const { return path_; }

 private:
  MappedFile(std::string path, const std::byte* data, std::size_t size)
      : path_(std::move(path)), data_(data), size_(size) {}

  std::string path_;
  const std::byte* data_;
  std::size_t size_;
};

}  // namespace rml::io

#endif  // RML_IO_MAPPED_FILE_H_

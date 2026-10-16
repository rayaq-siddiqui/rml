#ifndef RML_LLM_KV_CACHE_H_
#define RML_LLM_KV_CACHE_H_

// The keys and values of every token seen so far, kept so each new token
// attends to them without recomputing them.
// https://rayaq.ca/ml-models/kv-cache
//
// Storage comes in fixed-size pages of `page_size` tokens, each holding that
// span's keys and values for every layer. A page table maps a position to
// its page, so the cache grows a page at a time out of one arena reserved up
// front: nothing is allocated while decoding, and the arena's untouched pages
// are never made resident by the OS.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/llm/config.h"

namespace rml::llm {

class KvCache {
 public:
  // Room for `max_tokens` positions (rounded up to whole pages).
  static Expected<KvCache> Create(const ModelConfig& config, std::int64_t max_tokens,
                                  std::int64_t page_size = 16);

  std::int64_t size() const { return size_; }
  std::int64_t capacity() const { return num_pages_ * page_size_; }
  std::int64_t page_size() const { return page_size_; }
  std::int64_t num_layers() const { return num_layers_; }
  std::int64_t kv_size() const { return kv_size_; }
  // Pages currently mapped into the page table.
  std::int64_t pages_in_use() const { return static_cast<std::int64_t>(page_table_.size()); }

  // Makes positions [size, size + n) writable and counts them as stored.
  // OutOfRange, changing nothing, if they do not fit.
  Status Extend(std::int64_t n);
  // Forgets positions from `size` on, returning whole pages to the pool.
  void Truncate(std::int64_t size);
  void Clear() { Truncate(0); }

  // kv_size floats: all kv heads' keys (values) for one position and layer.
  float* Key(std::int64_t layer, std::int64_t position) { return Slot(layer, position, 0); }
  float* Value(std::int64_t layer, std::int64_t position) { return Slot(layer, position, 1); }
  const float* Key(std::int64_t layer, std::int64_t position) const {
    return const_cast<KvCache*>(this)->Slot(layer, position, 0);
  }
  const float* Value(std::int64_t layer, std::int64_t position) const {
    return const_cast<KvCache*>(this)->Slot(layer, position, 1);
  }

 private:
  struct FreeDeleter {
    void operator()(float* p) const;
  };

  KvCache() = default;
  float* Slot(std::int64_t layer, std::int64_t position, std::int64_t which) {
    RML_DCHECK(position >= 0 && position < size_, "position not in the cache");
    RML_DCHECK(layer >= 0 && layer < num_layers_, "layer out of range");
    const std::int64_t page = page_table_[static_cast<std::size_t>(position / page_size_)];
    const std::int64_t offset =
        ((page * num_layers_ + layer) * 2 + which) * page_size_ + position % page_size_;
    return arena_.get() + offset * kv_size_;
  }

  std::int64_t num_layers_ = 0;
  std::int64_t kv_size_ = 0;
  std::int64_t page_size_ = 0;
  std::int64_t num_pages_ = 0;
  std::int64_t size_ = 0;
  std::unique_ptr<float, FreeDeleter> arena_;
  std::vector<std::int64_t> page_table_;
  std::vector<std::int64_t> free_pages_;  // A stack: the last freed is reused first.
};

}  // namespace rml::llm

#endif  // RML_LLM_KV_CACHE_H_

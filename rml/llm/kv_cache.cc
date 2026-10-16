#include "rml/llm/kv_cache.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/config.h"

namespace rml::llm {

void KvCache::FreeDeleter::operator()(std::byte* p) const { std::free(p); }

Expected<KvCache> KvCache::Create(const ModelConfig& config, std::int64_t max_tokens,
                                  std::int64_t page_size, DType dtype) {
  if (config.num_layers <= 0 || config.kv_size() <= 0) {
    return InvalidArgumentError("kv cache needs layers and kv heads");
  }
  if (max_tokens <= 0 || page_size <= 0) {
    return InvalidArgumentError("kv cache needs a positive size and page size");
  }
  if (dtype != DType::kF32 && dtype != DType::kF16) {
    return InvalidArgumentError("kv cache entries must be f32 or f16");
  }
  KvCache cache;
  cache.num_layers_ = config.num_layers;
  cache.kv_size_ = config.kv_size();
  cache.page_size_ = page_size;
  cache.dtype_ = dtype;
  cache.num_pages_ = (max_tokens + page_size - 1) / page_size;
  const auto entries = static_cast<std::size_t>(cache.num_pages_ * cache.num_layers_ * 2 *
                                                page_size * cache.kv_size_);
  const std::size_t entry_bytes = DTypeStorageBytes(dtype, 1);
  // calloc rather than new[]: large zeroed allocations come straight from
  // mmap, so pages the cache never reaches cost no memory.
  cache.arena_.reset(static_cast<std::byte*>(std::calloc(entries, entry_bytes)));
  if (cache.arena_ == nullptr) {
    return OutOfRangeError("cannot reserve a kv cache of " + std::to_string(entries * entry_bytes) +
                           " bytes");
  }
  cache.page_table_.reserve(static_cast<std::size_t>(cache.num_pages_));
  cache.free_pages_.reserve(static_cast<std::size_t>(cache.num_pages_));
  for (std::int64_t p = cache.num_pages_ - 1; p >= 0; --p) {
    cache.free_pages_.push_back(p);
  }
  return cache;
}

void KvCache::Store(std::int64_t layer, std::int64_t position, const float* key,
                    const float* value) {
  if (dtype_ == DType::kF32) {
    std::copy_n(key, kv_size_, Key(layer, position));
    std::copy_n(value, kv_size_, Value(layer, position));
    return;
  }
  Float16* k = Slot<Float16>(layer, position, 0);
  Float16* v = Slot<Float16>(layer, position, 1);
  for (std::int64_t i = 0; i < kv_size_; ++i) {
    k[i] = Float16::FromFloat(key[i]);
    v[i] = Float16::FromFloat(value[i]);
  }
}

Status KvCache::Extend(std::int64_t n) {
  RML_CHECK(n >= 0, "cannot extend by a negative count");
  if (size_ + n > capacity()) {
    return OutOfRangeError("kv cache holds " + std::to_string(capacity()) + " tokens; " +
                           std::to_string(size_ + n) + " requested");
  }
  size_ += n;
  while (pages_in_use() * page_size_ < size_) {
    page_table_.push_back(free_pages_.back());
    free_pages_.pop_back();
  }
  return OkStatus();
}

void KvCache::Truncate(std::int64_t size) {
  RML_CHECK(size >= 0 && size <= size_, "truncate beyond the cache");
  size_ = size;
  while (pages_in_use() * page_size_ >= size_ + page_size_) {
    free_pages_.push_back(page_table_.back());
    page_table_.pop_back();
  }
}

}  // namespace rml::llm

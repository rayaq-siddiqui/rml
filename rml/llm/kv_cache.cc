#include "rml/llm/kv_cache.h"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>

#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/llm/config.h"

namespace rml::llm {

void KvCache::FreeDeleter::operator()(float* p) const { std::free(p); }

Expected<KvCache> KvCache::Create(const ModelConfig& config, std::int64_t max_tokens,
                                  std::int64_t page_size) {
  if (config.num_layers <= 0 || config.kv_size() <= 0) {
    return InvalidArgumentError("kv cache needs layers and kv heads");
  }
  if (max_tokens <= 0 || page_size <= 0) {
    return InvalidArgumentError("kv cache needs a positive size and page size");
  }
  KvCache cache;
  cache.num_layers_ = config.num_layers;
  cache.kv_size_ = config.kv_size();
  cache.page_size_ = page_size;
  cache.num_pages_ = (max_tokens + page_size - 1) / page_size;
  const auto floats = static_cast<std::size_t>(cache.num_pages_ * cache.num_layers_ * 2 *
                                               page_size * cache.kv_size_);
  // calloc rather than new[]: large zeroed allocations come straight from
  // mmap, so pages the cache never reaches cost no memory.
  cache.arena_.reset(static_cast<float*>(std::calloc(floats, sizeof(float))));
  if (cache.arena_ == nullptr) {
    return OutOfRangeError("cannot reserve a kv cache of " +
                           std::to_string(floats * sizeof(float)) + " bytes");
  }
  cache.page_table_.reserve(static_cast<std::size_t>(cache.num_pages_));
  cache.free_pages_.reserve(static_cast<std::size_t>(cache.num_pages_));
  for (std::int64_t p = cache.num_pages_ - 1; p >= 0; --p) {
    cache.free_pages_.push_back(p);
  }
  return cache;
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

#include "rml/llm/kv_cache.h"

#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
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
  if (dtype != DType::kF32 && dtype != DType::kF16 && dtype != DType::kI8) {
    return InvalidArgumentError("kv cache entries must be f32, f16 or i8");
  }
  KvCache cache;
  cache.num_layers_ = config.num_layers;
  cache.kv_size_ = config.kv_size();
  cache.page_size_ = page_size;
  cache.dtype_ = dtype;
  cache.num_pages_ = (max_tokens + page_size - 1) / page_size;
  if (dtype == DType::kI8) {
    while (cache.quant_group_ < 32 && config.head_dim % (cache.quant_group_ * 2) == 0) {
      cache.quant_group_ *= 2;
    }
    const std::int64_t value_bytes = (cache.kv_size_ + 3) / 4 * 4;
    cache.row_bytes_ = cache.num_groups() * static_cast<std::int64_t>(sizeof(float)) + value_bytes;
  } else {
    cache.row_bytes_ = static_cast<std::int64_t>(
        DTypeStorageBytes(dtype, static_cast<std::size_t>(cache.kv_size_)));
  }
  const auto rows = static_cast<std::size_t>(cache.num_pages_ * cache.num_layers_ * 2 * page_size);
  const auto row_bytes = static_cast<std::size_t>(cache.row_bytes_);
  // Large allocations come straight from mmap, so pages the cache never
  // reaches cost no memory. Attention hops between rows, a new 4 KiB page
  // almost every time; with 2 MiB pages, where Linux grants them, it misses
  // the TLB far less.
  void* arena = nullptr;
  constexpr std::size_t kHugePage = std::size_t{2} << 20;
  if (rows > std::numeric_limits<std::size_t>::max() / row_bytes ||
      ::posix_memalign(&arena, kHugePage, rows * row_bytes) != 0) {
    arena = nullptr;
  }
#if defined(__linux__)
  if (arena != nullptr) ::madvise(arena, rows * row_bytes, MADV_HUGEPAGE);
#endif
  cache.arena_.reset(static_cast<std::byte*>(arena));
  if (cache.arena_ == nullptr) {
    return OutOfRangeError("cannot reserve a kv cache of " + std::to_string(rows * row_bytes) +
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
  if (dtype_ == DType::kI8) {
    QuantizeRow(key, Row(layer, position, 0));
    QuantizeRow(value, Row(layer, position, 1));
    return;
  }
  const auto size = static_cast<std::size_t>(kv_size_);
  FloatToHalf(key, Slot<Float16>(layer, position, 0), size);
  FloatToHalf(value, Slot<Float16>(layer, position, 1), size);
}

void KvCache::QuantizeRow(const float* x, std::byte* row) const {
  auto* scales = reinterpret_cast<float*>(row);
  auto* values = reinterpret_cast<std::int8_t*>(row + num_groups() * sizeof(float));
  for (std::int64_t g = 0; g < num_groups(); ++g) {
    const float* xg = x + g * quant_group_;
    float amax = 0.0f;
    for (std::int64_t i = 0; i < quant_group_; ++i) amax = std::max(amax, std::fabs(xg[i]));
    const float scale = amax / 127.0f;
    const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;
    scales[g] = scale;
    for (std::int64_t i = 0; i < quant_group_; ++i) {
      values[g * quant_group_ + i] = static_cast<std::int8_t>(std::lround(xg[i] * inv));
    }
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

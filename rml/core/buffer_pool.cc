#include "rml/core/buffer_pool.h"

#include <cstddef>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "rml/core/allocator.h"

namespace rml {
namespace {

thread_local std::shared_ptr<BufferPool> current_pool;

}  // namespace

BufferPool::~BufferPool() {
  for (auto& [bytes, blocks] : free_) {
    for (void* p : blocks) AlignedFree(p);
  }
}

void* BufferPool::Acquire(std::size_t bytes) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = free_.find(bytes);
    if (it != free_.end() && !it->second.empty()) {
      void* p = it->second.back();
      it->second.pop_back();
      cached_bytes_ -= bytes;
      return p;
    }
  }
  return AlignedAlloc(bytes);
}

void BufferPool::Release(void* ptr, std::size_t bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  free_[bytes].push_back(ptr);
  cached_bytes_ += bytes;
}

std::size_t BufferPool::cached_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return cached_bytes_;
}

std::size_t BufferPool::cached_blocks() const {
  std::lock_guard<std::mutex> lock(mu_);
  std::size_t n = 0;
  for (const auto& [bytes, blocks] : free_) n += blocks.size();
  return n;
}

BufferPool* CurrentBufferPool() { return current_pool.get(); }
std::shared_ptr<BufferPool> CurrentBufferPoolShared() { return current_pool; }

ScopedBufferPool::ScopedBufferPool(std::shared_ptr<BufferPool> pool)
    : previous_(std::exchange(current_pool, std::move(pool))) {}

ScopedBufferPool::~ScopedBufferPool() { current_pool = std::move(previous_); }

}  // namespace rml

#ifndef RML_CORE_BUFFER_POOL_H_
#define RML_CORE_BUFFER_POOL_H_

// A cache of freed tensor buffers, keyed by exact size.
//
// A model run with static shapes allocates the same sizes every time. While a
// ScopedBufferPool is active on a thread, Tensor storage allocated on that
// thread comes from the pool, and goes back to it when the last tensor using
// it dies. Later runs reuse warm memory instead of mapping and faulting in
// fresh pages for every op. Blocks are 64-byte aligned like every tensor
// buffer.

#include <cstddef>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace rml {

class BufferPool {
 public:
  BufferPool() = default;
  ~BufferPool();
  BufferPool(const BufferPool&) = delete;
  BufferPool& operator=(const BufferPool&) = delete;

  // A cached block of exactly `bytes`, or a new one; nullptr if allocation
  // fails. Thread-safe.
  void* Acquire(std::size_t bytes);
  // Returns a block from Acquire for reuse. Thread-safe.
  void Release(void* ptr, std::size_t bytes);

  std::size_t cached_bytes() const;
  std::size_t cached_blocks() const;

 private:
  mutable std::mutex mu_;
  std::unordered_map<std::size_t, std::vector<void*>> free_;
  std::size_t cached_bytes_ = 0;
};

// The pool tensor storage on this thread allocates from, or null.
BufferPool* CurrentBufferPool();
// Shared ownership of the current pool, so buffers can return to it after
// the scope ends.
std::shared_ptr<BufferPool> CurrentBufferPoolShared();

// Makes `pool` the current pool on this thread until destroyed; nests.
class ScopedBufferPool {
 public:
  explicit ScopedBufferPool(std::shared_ptr<BufferPool> pool);
  ~ScopedBufferPool();
  ScopedBufferPool(const ScopedBufferPool&) = delete;
  ScopedBufferPool& operator=(const ScopedBufferPool&) = delete;

 private:
  std::shared_ptr<BufferPool> previous_;
};

}  // namespace rml

#endif  // RML_CORE_BUFFER_POOL_H_

#ifndef RML_CORE_ALLOCATOR_H_
#define RML_CORE_ALLOCATOR_H_

// Aligned heap allocation and a bump arena.
//
// Tensor storage is aligned to 64 bytes: one cache line on x86 and Apple
// Silicon, and enough for any SIMD load. Every heap allocation made for
// tensors goes through AlignedAlloc so AllocationStats can prove that the
// decode loop allocates nothing.

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace rml {

inline constexpr std::size_t kDefaultAlignment = 64;

// Returns memory aligned to `alignment` (a power of two), or nullptr if
// `bytes` cannot be allocated. AlignedAlloc(0) returns a non-null pointer
// that must still be freed.
void* AlignedAlloc(std::size_t bytes, std::size_t alignment = kDefaultAlignment);
void AlignedFree(void* ptr);

// Process-wide counters for AlignedAlloc. Cheap relaxed atomics, always on.
struct AllocationStats {
  std::int64_t allocations = 0;  // Total AlignedAlloc calls that succeeded.
  std::int64_t frees = 0;
  std::int64_t live_bytes = 0;
  std::int64_t peak_bytes = 0;
};
AllocationStats GetAllocationStats();
void ResetPeakAllocation();

// A bump allocator over one aligned block. Allocate is a pointer bump;
// memory is reclaimed all at once by Reset or by rewinding to a Marker.
// Used for per-forward-pass scratch so the hot loop never touches the heap.
class Arena {
 public:
  using Marker = std::size_t;

  explicit Arena(std::size_t capacity_bytes);
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  Arena(Arena&& other) noexcept;
  Arena& operator=(Arena&& other) noexcept;

  // Returns nullptr when the arena is full; callers size arenas up front.
  void* Allocate(std::size_t bytes, std::size_t alignment = kDefaultAlignment);

  template <class T>
  T* AllocateArray(std::size_t count) {
    return static_cast<T*>(Allocate(
        count * sizeof(T), alignof(T) > kDefaultAlignment ? alignof(T) : kDefaultAlignment));
  }

  Marker Mark() const { return used_; }
  void Rewind(Marker marker);
  void Reset() { used_ = 0; }

  std::size_t capacity() const { return capacity_; }
  std::size_t used() const { return used_; }
  std::size_t peak() const { return peak_; }

 private:
  std::byte* data_ = nullptr;
  std::size_t capacity_ = 0;
  std::size_t used_ = 0;
  std::size_t peak_ = 0;
};

}  // namespace rml

#endif  // RML_CORE_ALLOCATOR_H_

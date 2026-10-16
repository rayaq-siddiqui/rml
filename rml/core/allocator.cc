#include "rml/core/allocator.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>

#include "rml/core/check.h"

namespace rml {
namespace {

// Each block stores its size just before the aligned pointer so AlignedFree
// can update the counters without a lookup table.
struct Header {
  void* raw;
  std::size_t bytes;
};

std::atomic<std::int64_t> g_allocations{0};
std::atomic<std::int64_t> g_frees{0};
std::atomic<std::int64_t> g_live_bytes{0};
std::atomic<std::int64_t> g_peak_bytes{0};

void UpdatePeak(std::int64_t live) {
  std::int64_t peak = g_peak_bytes.load(std::memory_order_relaxed);
  while (live > peak &&
         !g_peak_bytes.compare_exchange_weak(peak, live, std::memory_order_relaxed)) {
  }
}

bool IsPowerOfTwo(std::size_t x) { return x != 0 && (x & (x - 1)) == 0; }

}  // namespace

void* AlignedAlloc(std::size_t bytes, std::size_t alignment) {
  RML_CHECK(IsPowerOfTwo(alignment), "alignment must be a power of two");
  if (alignment < alignof(Header)) alignment = alignof(Header);
  const std::size_t overhead = sizeof(Header) + alignment - 1;
  if (bytes > SIZE_MAX - overhead) return nullptr;
  void* raw = std::malloc(bytes + overhead);
  if (raw == nullptr) return nullptr;

  const auto base = reinterpret_cast<std::uintptr_t>(raw) + sizeof(Header);
  const std::uintptr_t aligned = (base + alignment - 1) & ~(std::uintptr_t{alignment} - 1);
  auto* header = reinterpret_cast<Header*>(aligned) - 1;
  header->raw = raw;
  header->bytes = bytes;

  g_allocations.fetch_add(1, std::memory_order_relaxed);
  const auto size = static_cast<std::int64_t>(bytes);
  UpdatePeak(g_live_bytes.fetch_add(size, std::memory_order_relaxed) + size);
  return reinterpret_cast<void*>(aligned);
}

void AlignedFree(void* ptr) {
  if (ptr == nullptr) return;
  const Header* header = static_cast<Header*>(ptr) - 1;
  g_frees.fetch_add(1, std::memory_order_relaxed);
  g_live_bytes.fetch_sub(static_cast<std::int64_t>(header->bytes), std::memory_order_relaxed);
  std::free(header->raw);
}

AllocationStats GetAllocationStats() {
  return {g_allocations.load(std::memory_order_relaxed), g_frees.load(std::memory_order_relaxed),
          g_live_bytes.load(std::memory_order_relaxed),
          g_peak_bytes.load(std::memory_order_relaxed)};
}

void ResetPeakAllocation() {
  g_peak_bytes.store(g_live_bytes.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

Arena::Arena(std::size_t capacity_bytes)
    : data_(static_cast<std::byte*>(AlignedAlloc(capacity_bytes))), capacity_(capacity_bytes) {
  RML_CHECK(data_ != nullptr, "arena allocation failed");
}

Arena::~Arena() { AlignedFree(data_); }

Arena::Arena(Arena&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      capacity_(std::exchange(other.capacity_, 0)),
      used_(std::exchange(other.used_, 0)),
      peak_(std::exchange(other.peak_, 0)) {}

Arena& Arena::operator=(Arena&& other) noexcept {
  if (this != &other) {
    AlignedFree(data_);
    data_ = std::exchange(other.data_, nullptr);
    capacity_ = std::exchange(other.capacity_, 0);
    used_ = std::exchange(other.used_, 0);
    peak_ = std::exchange(other.peak_, 0);
  }
  return *this;
}

void* Arena::Allocate(std::size_t bytes, std::size_t alignment) {
  RML_DCHECK(IsPowerOfTwo(alignment), "alignment must be a power of two");
  // data_ is 64-byte aligned, so aligning the offset aligns the pointer for
  // alignments up to 64; larger ones align the absolute address.
  const auto base = reinterpret_cast<std::uintptr_t>(data_);
  const std::uintptr_t start = (base + used_ + alignment - 1) & ~(std::uintptr_t{alignment} - 1);
  const std::size_t offset = start - base;
  if (offset > capacity_ || bytes > capacity_ - offset) return nullptr;
  used_ = offset + bytes;
  if (used_ > peak_) peak_ = used_;
  return data_ + offset;
}

void Arena::Rewind(Marker marker) {
  RML_CHECK(marker <= used_, "rewinding to a marker past the current position");
  used_ = marker;
}

}  // namespace rml

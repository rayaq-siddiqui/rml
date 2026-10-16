#include "rml/core/allocator.h"

#include <cstdint>
#include <cstring>
#include <utility>

#include "gtest/gtest.h"

namespace rml {
namespace {

bool IsAligned(const void* p, std::size_t alignment) {
  return reinterpret_cast<std::uintptr_t>(p) % alignment == 0;
}

TEST(AlignedAllocTest, ReturnsAlignedWritableMemory) {
  for (std::size_t alignment : {8, 16, 64, 128, 4096}) {
    for (std::size_t bytes : {0, 1, 63, 64, 1000, 1 << 20}) {
      void* p = AlignedAlloc(bytes, alignment);
      ASSERT_NE(p, nullptr);
      EXPECT_TRUE(IsAligned(p, alignment)) << alignment << " " << bytes;
      std::memset(p, 0xab, bytes);
      AlignedFree(p);
    }
  }
}

TEST(AlignedAllocTest, DefaultsToCacheLine) {
  void* p = AlignedAlloc(10);
  EXPECT_TRUE(IsAligned(p, 64));
  AlignedFree(p);
}

TEST(AlignedAllocTest, FreeNullIsNoOp) { AlignedFree(nullptr); }

TEST(AlignedAllocTest, HugeRequestFails) { EXPECT_EQ(AlignedAlloc(SIZE_MAX - 8), nullptr); }

TEST(AlignedAllocTest, NonPowerOfTwoAlignmentDies) {
  EXPECT_DEATH(AlignedAlloc(16, 48), "power of two");
}

TEST(AllocationStatsTest, TracksLiveAndPeakBytes) {
  const AllocationStats before = GetAllocationStats();
  ResetPeakAllocation();
  void* a = AlignedAlloc(1000);
  void* b = AlignedAlloc(500);
  AllocationStats mid = GetAllocationStats();
  EXPECT_EQ(mid.allocations - before.allocations, 2);
  EXPECT_EQ(mid.live_bytes - before.live_bytes, 1500);
  EXPECT_GE(mid.peak_bytes, before.live_bytes + 1500);
  AlignedFree(a);
  AlignedFree(b);
  AllocationStats after = GetAllocationStats();
  EXPECT_EQ(after.frees - before.frees, 2);
  EXPECT_EQ(after.live_bytes, before.live_bytes);
  EXPECT_GE(after.peak_bytes, before.live_bytes + 1500);
}

TEST(ArenaTest, AllocatesAlignedAndBumps) {
  Arena arena(1024);
  void* a = arena.Allocate(10);
  void* b = arena.Allocate(10);
  EXPECT_TRUE(IsAligned(a, 64));
  EXPECT_TRUE(IsAligned(b, 64));
  EXPECT_EQ(static_cast<std::byte*>(b) - static_cast<std::byte*>(a), 64);
  EXPECT_EQ(arena.used(), 74u);
  void* c = arena.Allocate(4, 4);
  EXPECT_EQ(static_cast<std::byte*>(c) - static_cast<std::byte*>(a), 76);
}

TEST(ArenaTest, LargeAlignment) {
  Arena arena(8192);
  arena.Allocate(1);
  void* p = arena.Allocate(16, 1024);
  ASSERT_NE(p, nullptr);
  EXPECT_TRUE(IsAligned(p, 1024));
}

TEST(ArenaTest, ReturnsNullWhenFull) {
  Arena arena(128);
  EXPECT_NE(arena.Allocate(100), nullptr);
  EXPECT_EQ(arena.Allocate(100), nullptr);
  EXPECT_EQ(arena.Allocate(SIZE_MAX), nullptr);
  EXPECT_NE(arena.Allocate(0), nullptr);
}

TEST(ArenaTest, MarkRewindReset) {
  Arena arena(1024);
  arena.Allocate(100);
  const Arena::Marker mark = arena.Mark();
  void* first = arena.Allocate(200);
  arena.Rewind(mark);
  EXPECT_EQ(arena.used(), 100u);
  EXPECT_EQ(arena.Allocate(200), first);
  EXPECT_EQ(arena.peak(), arena.used());
  arena.Reset();
  EXPECT_EQ(arena.used(), 0u);
  EXPECT_GT(arena.peak(), 0u);
}

TEST(ArenaTest, RewindPastEndDies) {
  Arena arena(64);
  EXPECT_DEATH(arena.Rewind(10), "marker");
}

TEST(ArenaTest, AllocateArrayAndMove) {
  Arena arena(1024);
  float* f = arena.AllocateArray<float>(16);
  for (int i = 0; i < 16; ++i) f[i] = static_cast<float>(i);
  Arena moved = std::move(arena);
  EXPECT_EQ(moved.used(), 64u);
  EXPECT_EQ(arena.capacity(), 0u);
  EXPECT_EQ(f[15], 15.0f);
}

TEST(ArenaTest, AllocatingFromArenaDoesNotTouchHeap) {
  Arena arena(4096);
  const std::int64_t before = GetAllocationStats().allocations;
  for (int i = 0; i < 100; ++i) {
    arena.Reset();
    arena.Allocate(1000);
    arena.Allocate(1000);
  }
  EXPECT_EQ(GetAllocationStats().allocations, before);
}

}  // namespace
}  // namespace rml

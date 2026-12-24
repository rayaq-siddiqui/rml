#include "rml/core/thread_pool.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <new>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

// Counts every heap allocation in the process so the dispatch path can be
// shown to allocate nothing.
// ASan installs its own operator new; replacing it here would mismatch with
// allocations made inside the sanitizer runtime, so count only in plain builds.
#if defined(__SANITIZE_ADDRESS__)
#define RML_COUNT_ALLOCATIONS 0
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define RML_COUNT_ALLOCATIONS 0
#endif
#endif
#ifndef RML_COUNT_ALLOCATIONS
#define RML_COUNT_ALLOCATIONS 1
#endif

std::atomic<std::int64_t> g_heap_allocations{0};

#if RML_COUNT_ALLOCATIONS
// GCC flags free() on memory from operator new once inlined, not knowing that
// operator new is the malloc wrapper just above.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void* operator new(std::size_t size) {
  g_heap_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace rml {
namespace {

class ThreadPoolTest : public testing::TestWithParam<int> {};

TEST_P(ThreadPoolTest, CoversRangeExactlyOnce) {
  ThreadPool pool(GetParam());
  for (std::int64_t n : {0, 1, 7, 100, 1000, 12345}) {
    std::vector<std::atomic<int>> hits(static_cast<std::size_t>(n));
    pool.ParallelFor(0, n, 1, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t i = lo; i < hi; ++i) hits[static_cast<std::size_t>(i)]++;
    });
    for (std::int64_t i = 0; i < n; ++i) EXPECT_EQ(hits[static_cast<std::size_t>(i)], 1) << i;
  }
}

TEST_P(ThreadPoolTest, OffsetRangeAndGrain) {
  ThreadPool pool(GetParam());
  std::atomic<std::int64_t> sum{0};
  std::atomic<int> short_chunks{0};
  pool.ParallelFor(10, 1010, 64, [&](std::int64_t lo, std::int64_t hi) {
    if (hi - lo < 64 && hi != 1010) short_chunks++;
    std::int64_t local = 0;
    for (std::int64_t i = lo; i < hi; ++i) local += i;
    sum += local;
  });
  EXPECT_EQ(sum, (10 + 1009) * 1000 / 2);
  EXPECT_EQ(short_chunks, 0);
}

TEST_P(ThreadPoolTest, ChunksAreDeterministic) {
  ThreadPool pool(GetParam());
  const auto boundaries = [&] {
    std::mutex mu;
    std::set<std::pair<std::int64_t, std::int64_t>> chunks;
    pool.ParallelFor(0, 1000, 10, [&](std::int64_t lo, std::int64_t hi) {
      std::lock_guard<std::mutex> lock(mu);
      chunks.emplace(lo, hi);
    });
    return chunks;
  };
  const auto first = boundaries();
  for (int i = 0; i < 20; ++i) EXPECT_EQ(boundaries(), first);
}

TEST_P(ThreadPoolTest, NestedCallsRunInline) {
  ThreadPool pool(GetParam());
  std::atomic<std::int64_t> total{0};
  pool.ParallelFor(0, 8, 1, [&](std::int64_t lo, std::int64_t hi) {
    for (std::int64_t i = lo; i < hi; ++i) {
      pool.ParallelFor(0, 100, 1, [&](std::int64_t a, std::int64_t b) { total += b - a; });
    }
  });
  EXPECT_EQ(total, 800);
}

TEST_P(ThreadPoolTest, ManyBackToBackLoops) {
  ThreadPool pool(GetParam());
  std::int64_t total = 0;
  for (int iter = 0; iter < 2000; ++iter) {
    std::atomic<std::int64_t> sum{0};
    pool.ParallelFor(0, 64, 1, [&](std::int64_t lo, std::int64_t hi) { sum += hi - lo; });
    total += sum;
  }
  EXPECT_EQ(total, 2000 * 64);
}

TEST_P(ThreadPoolTest, ConcurrentCallersAreSerialized) {
  ThreadPool pool(GetParam());
  std::atomic<std::int64_t> sum{0};
  std::vector<std::thread> callers;
  for (int t = 0; t < 4; ++t) {
    callers.emplace_back([&] {
      for (int iter = 0; iter < 50; ++iter) {
        pool.ParallelFor(0, 100, 1, [&](std::int64_t lo, std::int64_t hi) { sum += hi - lo; });
      }
    });
  }
  for (std::thread& t : callers) t.join();
  EXPECT_EQ(sum, 4 * 50 * 100);
}

TEST_P(ThreadPoolTest, DispatchDoesNotAllocate) {
  if (!RML_COUNT_ALLOCATIONS) GTEST_SKIP() << "allocation counting off under ASan";
  ThreadPool pool(GetParam());
  std::atomic<std::int64_t> sum{0};
  const auto body = [&](std::int64_t lo, std::int64_t hi) { sum += hi - lo; };
  pool.ParallelFor(0, 1000, 1, body);
  const std::int64_t before = g_heap_allocations.load();
  for (int i = 0; i < 100; ++i) pool.ParallelFor(0, 1000, 1, body);
  EXPECT_EQ(g_heap_allocations.load(), before);
  EXPECT_EQ(sum, 101 * 1000);
}

TEST_P(ThreadPoolTest, OneThreadIsAvailableInsideALoop) {
  ThreadPool pool(GetParam());
  EXPECT_EQ(pool.available_threads(), pool.num_threads());
  std::atomic<int> wrong{0};
  pool.ParallelFor(0, 64, 1, [&](std::int64_t, std::int64_t) {
    if (pool.available_threads() != 1) ++wrong;
  });
  EXPECT_EQ(wrong, 0);
  EXPECT_EQ(pool.available_threads(), pool.num_threads());
}

INSTANTIATE_TEST_SUITE_P(Threads, ThreadPoolTest, testing::Values(1, 2, 4, 8));

TEST_P(ThreadPoolTest, PinnedLoopsKeepTheirThreads) {
  ThreadPool pool(GetParam());
  const std::int64_t n = pool.num_threads();
  std::vector<std::thread::id> first(static_cast<std::size_t>(n));
  pool.ParallelForPinned(
      n, [&](std::int64_t i) { first[static_cast<std::size_t>(i)] = std::this_thread::get_id(); });
  EXPECT_EQ(std::set<std::thread::id>(first.begin(), first.end()).size(), first.size());
  EXPECT_EQ(first[0], std::this_thread::get_id());
  for (int round = 0; round < 50; ++round) {
    for (const std::int64_t used : {std::int64_t{0}, n / 2, n}) {
      std::vector<int> same(static_cast<std::size_t>(n), -1);
      pool.ParallelForPinned(used, [&](std::int64_t i) {
        const auto at = static_cast<std::size_t>(i);
        same[at] = first[at] == std::this_thread::get_id() ? 1 : 0;
      });
      for (std::int64_t i = 0; i < n; ++i) {
        EXPECT_EQ(same[static_cast<std::size_t>(i)], i < used ? 1 : -1);
      }
    }
    pool.ParallelFor(0, 100, 1, [](std::int64_t, std::int64_t) {});
  }
}

TEST(ThreadPoolDefaultTest, DefaultPoolWorks) {
  EXPECT_GE(ThreadPool::Default().num_threads(), 1);
  std::atomic<std::int64_t> sum{0};
  ParallelFor(0, 500, 1, [&](std::int64_t lo, std::int64_t hi) { sum += hi - lo; });
  EXPECT_EQ(sum, 500);
}

TEST(ThreadPoolDeathTest, NeedsAThread) { EXPECT_DEATH(ThreadPool(0), "at least one thread"); }

}  // namespace
}  // namespace rml

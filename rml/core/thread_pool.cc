#include "rml/core/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>

#include "rml/core/check.h"

namespace rml {
namespace {

// Set while a thread runs chunks, so nested ParallelFor calls run inline.
thread_local bool in_parallel_region = false;

// Enough chunks per thread to even out uneven chunk costs, few enough that
// the per-chunk overhead stays small.
constexpr std::int64_t kChunksPerThread = 4;

// How often the caller polls for workers leaving a job before it yields its
// core to them.
constexpr int kSpinsBeforeYield = 1 << 8;

// How long an idle worker spins before it sleeps: RML_THREAD_SPIN_US, else
// `preferred`. Spinning 50 us makes models of many small ops 15-25% faster on an idle
// machine and up to 25% slower on one whose cores are busy with other work;
// 0 sleeps at once.
std::chrono::microseconds SpinBeforeSleep(std::chrono::microseconds preferred) {
  if (const char* env = std::getenv("RML_THREAD_SPIN_US")) {
    const int us = std::atoi(env);
    if (us >= 0) return std::chrono::microseconds(us);
  }
  return preferred;
}

int DefaultThreadCount() {
  if (const char* env = std::getenv("RML_NUM_THREADS")) {
    const int n = std::atoi(env);
    if (n > 0) return n;
  }
  return std::max(1u, std::thread::hardware_concurrency());
}

}  // namespace

ThreadPool::ThreadPool(int num_threads, std::chrono::microseconds spin)
    : spin_(SpinBeforeSleep(spin)), shares_(static_cast<std::size_t>(std::max(num_threads, 1))) {
  RML_CHECK(num_threads >= 1, "a thread pool needs at least one thread");
  workers_.reserve(static_cast<std::size_t>(num_threads - 1));
  for (int i = 1; i < num_threads; ++i) workers_.emplace_back([this, i] { WorkerLoop(i); });
}

ThreadPool::~ThreadPool() {
  stop_.store(true);
  { std::lock_guard<std::mutex> lock(sleep_mutex_); }
  start_cv_.notify_all();
  for (std::thread& t : workers_) t.join();
}

ThreadPool& ThreadPool::Default() {
  static ThreadPool* pool = new ThreadPool(DefaultThreadCount());
  return *pool;
}

int ThreadPool::available_threads() const { return in_parallel_region ? 1 : num_threads(); }

std::int64_t ThreadPool::NumChunks(std::int64_t n, std::int64_t grain) const {
  if (available_threads() == 1) return 1;
  grain = std::max<std::int64_t>(grain, 1);
  const std::int64_t by_grain = n / grain;
  return std::clamp<std::int64_t>(by_grain, 1, num_threads() * kChunksPerThread);
}

void ThreadPool::Run(const Job& job) {
  std::lock_guard<std::mutex> call_lock(call_mutex_);
  job_.store(&job, std::memory_order_relaxed);
  if (!job.pinned) {
    const auto threads = static_cast<std::uint64_t>(num_threads());
    const auto chunks = static_cast<std::uint64_t>(job.num_chunks);
    for (std::uint64_t t = 0; t < threads; ++t) {
      shares_[t].range.store((chunks * t / threads) << 32 | (chunks * (t + 1) / threads),
                             std::memory_order_relaxed);
    }
  }
  pending_workers_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);
  // Sequentially consistent with the sleeper's increment of sleeping_workers_
  // and its re-check of generation_: either the sleeper sees the new
  // generation, or this thread sees it asleep and wakes it.
  generation_.fetch_add(1);
  if (sleeping_workers_.load() > 0) {
    {
      std::lock_guard<std::mutex> lock(sleep_mutex_);
    }
    start_cv_.notify_all();
  }
  WorkOn(job, 0);
  // Wait for every worker to leave the job, not just for the chunks to finish:
  // `job` lives on this thread's stack.
  for (int spin = 0; pending_workers_.load(std::memory_order_acquire) != 0; ++spin) {
    if (spin >= kSpinsBeforeYield) std::this_thread::yield();
  }
  job_.store(nullptr, std::memory_order_relaxed);
}

void ThreadPool::CheckPinned(std::int64_t n) const {
  RML_CHECK(n <= available_threads(), "a pinned loop needs a thread per index");
}

std::int64_t ThreadPool::TakeChunk(int thread) {
  constexpr std::uint64_t kLast = 0xFFFFFFFF;
  const int threads = num_threads();
  for (int i = 0; i < threads; ++i) {
    const bool own = i == 0;
    std::atomic<std::uint64_t>& range =
        shares_[static_cast<std::size_t>((thread + i) % threads)].range;
    std::uint64_t seen = range.load(std::memory_order_relaxed);
    while (seen >> 32 < (seen & kLast)) {
      const std::uint64_t left = own ? seen + (std::uint64_t{1} << 32) : seen - 1;
      if (range.compare_exchange_weak(seen, left, std::memory_order_relaxed)) {
        return static_cast<std::int64_t>(own ? seen >> 32 : left & kLast);
      }
    }
  }
  return -1;
}

void ThreadPool::WorkOn(const Job& job, int thread) {
  in_parallel_region = true;
  if (job.pinned) {
    if (thread < job.num_chunks) job.run(job.ctx, thread);
    in_parallel_region = false;
    return;
  }
  for (std::int64_t chunk = TakeChunk(thread); chunk >= 0; chunk = TakeChunk(thread)) {
    job.run(job.ctx, chunk);
  }
  in_parallel_region = false;
}

void ThreadPool::WorkerLoop(int thread) {
  std::uint64_t seen = 0;
  while (true) {
    // Spin first: in a model, the next parallel loop usually follows within
    // microseconds.
    const auto deadline = std::chrono::steady_clock::now() + spin_;
    std::uint64_t generation = generation_.load(std::memory_order_acquire);
    for (int spin = 0; generation == seen && !stop_.load(std::memory_order_relaxed); ++spin) {
      if (spin % 64 == 63 && std::chrono::steady_clock::now() > deadline) break;
      generation = generation_.load(std::memory_order_acquire);
    }
    if (generation == seen && !stop_.load()) {
      std::unique_lock<std::mutex> lock(sleep_mutex_);
      sleeping_workers_.fetch_add(1);
      start_cv_.wait(lock, [&] { return stop_.load() || generation_.load() != seen; });
      sleeping_workers_.fetch_sub(1);
      generation = generation_.load(std::memory_order_acquire);
    }
    if (stop_.load()) return;
    seen = generation;
    WorkOn(*job_.load(std::memory_order_relaxed), thread);
    pending_workers_.fetch_sub(1, std::memory_order_release);
  }
}

}  // namespace rml

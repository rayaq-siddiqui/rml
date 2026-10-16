#include "rml/core/thread_pool.h"

#include <algorithm>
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

int DefaultThreadCount() {
  if (const char* env = std::getenv("RML_NUM_THREADS")) {
    const int n = std::atoi(env);
    if (n > 0) return n;
  }
  return std::max(1u, std::thread::hardware_concurrency());
}

}  // namespace

ThreadPool::ThreadPool(int num_threads) {
  RML_CHECK(num_threads >= 1, "a thread pool needs at least one thread");
  workers_.reserve(static_cast<std::size_t>(num_threads - 1));
  for (int i = 1; i < num_threads; ++i) workers_.emplace_back([this] { WorkerLoop(); });
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  start_cv_.notify_all();
  for (std::thread& t : workers_) t.join();
}

ThreadPool& ThreadPool::Default() {
  static ThreadPool* pool = new ThreadPool(DefaultThreadCount());
  return *pool;
}

std::int64_t ThreadPool::NumChunks(std::int64_t n, std::int64_t grain) const {
  if (workers_.empty() || in_parallel_region) return 1;
  grain = std::max<std::int64_t>(grain, 1);
  const std::int64_t by_grain = n / grain;
  return std::clamp<std::int64_t>(by_grain, 1, num_threads() * kChunksPerThread);
}

void ThreadPool::Run(const Job& job) {
  std::lock_guard<std::mutex> call_lock(call_mutex_);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    job_ = &job;
    next_chunk_.store(0, std::memory_order_relaxed);
    pending_workers_ = static_cast<int>(workers_.size());
    ++generation_;
  }
  start_cv_.notify_all();
  WorkOn(job);
  // Wait for every worker to leave the job, not just for the chunks to finish:
  // `job` lives on this thread's stack.
  std::unique_lock<std::mutex> lock(mutex_);
  done_cv_.wait(lock, [this] { return pending_workers_ == 0; });
  job_ = nullptr;
}

void ThreadPool::WorkOn(const Job& job) {
  in_parallel_region = true;
  for (std::int64_t chunk = next_chunk_.fetch_add(1, std::memory_order_relaxed);
       chunk < job.num_chunks; chunk = next_chunk_.fetch_add(1, std::memory_order_relaxed)) {
    job.run(job.ctx, chunk);
  }
  in_parallel_region = false;
}

void ThreadPool::WorkerLoop() {
  std::uint64_t seen = 0;
  while (true) {
    const Job* job = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      start_cv_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_) return;
      seen = generation_;
      job = job_;
    }
    WorkOn(*job);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (--pending_workers_ == 0) done_cv_.notify_one();
    }
  }
}

}  // namespace rml

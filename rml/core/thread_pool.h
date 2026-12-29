#ifndef RML_CORE_THREAD_POOL_H_
#define RML_CORE_THREAD_POOL_H_

// A persistent pool of worker threads for data-parallel loops.
// https://rayaq.ca/ml-models/gpu-execution
//
// ParallelFor splits [begin, end) into chunks and runs them on the workers and
// the calling thread, returning once every chunk has finished. Chunk
// boundaries depend only on the range, the grain and the thread count, never
// on timing, so a reduction that writes one partial result per chunk is
// deterministic. Dispatching a loop does not allocate.
//
// Every thread starts on its own share of the chunks, a run of neighbours, and
// helps the others once that is done. A thread mostly walks through adjacent
// memory then, so what a kernel fetches ahead of a chunk's end is what the same
// thread reads next.
//
// A ParallelFor issued from inside a running chunk runs serially on the
// calling thread instead of deadlocking. Concurrent ParallelFor calls from
// different threads are serialized.
//
// Workers spin for a short while after each loop before they sleep, and the
// caller spins while it waits for them, so a graph of many small parallel
// loops pays a few cache-line transfers per loop rather than a futex wake and
// wait for every worker. RML_THREAD_SPIN_US sets how long workers spin
// (default 50; 0 for machines shared with other busy processes).

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace rml {

class ThreadPool {
 public:
  // How long idle workers spin before they sleep, unless RML_THREAD_SPIN_US
  // says otherwise.
  static constexpr std::chrono::microseconds kDefaultSpin{50};

  // `num_threads` counts the calling thread, so 1 means no workers. A longer
  // `spin` suits a program that owns its cores and has serial work between
  // its loops, such as text generation.
  explicit ThreadPool(int num_threads, std::chrono::microseconds spin = kDefaultSpin);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  // The process-wide pool, sized by the RML_NUM_THREADS environment variable
  // or else std::thread::hardware_concurrency().
  static ThreadPool& Default();

  int num_threads() const { return static_cast<int>(workers_.size()) + 1; }

  // The threads a ParallelFor called now would run on: 1 inside another loop,
  // where it runs inline.
  int available_threads() const;

  // Calls fn(chunk_begin, chunk_end) over disjoint chunks covering
  // [begin, end), each at least `grain` long (except possibly the last).
  template <class Fn>
  void ParallelFor(std::int64_t begin, std::int64_t end, std::int64_t grain, Fn&& fn) {
    if (end <= begin) return;
    const std::int64_t n = end - begin;
    const std::int64_t num_chunks = NumChunks(n, grain);
    if (num_chunks == 1) {
      fn(begin, end);
      return;
    }
    const std::int64_t chunk_size = (n + num_chunks - 1) / num_chunks;
    struct Context {
      std::remove_reference_t<Fn>* fn;
      std::int64_t begin, end, chunk_size;
    } ctx{&fn, begin, end, chunk_size};
    Run({[](const void* p, std::int64_t chunk) {
           const auto& c = *static_cast<const Context*>(p);
           const std::int64_t lo = c.begin + chunk * c.chunk_size;
           const std::int64_t hi = lo + c.chunk_size < c.end ? lo + c.chunk_size : c.end;
           (*c.fn)(lo, hi);
         },
         &ctx, (n + chunk_size - 1) / chunk_size, false});
  }

  // Calls fn(i) for i in [0, n), n <= available_threads(), with each i on the
  // same thread in every call. A chain of loops over the same split of a model,
  // such as the steps of a recurrence, then finds its share of the weights and
  // the state in that core's caches; ParallelFor would shuffle them.
  template <class Fn>
  void ParallelForPinned(std::int64_t n, Fn&& fn) {
    CheckPinned(n);
    if (n <= 1) {
      if (n == 1) fn(std::int64_t{0});
      return;
    }
    struct Context {
      std::remove_reference_t<Fn>* fn;
    } ctx{&fn};
    Run({[](const void* p, std::int64_t i) { (*static_cast<const Context*>(p)->fn)(i); }, &ctx, n,
         true});
  }

 private:
  struct Job {
    void (*run)(const void* ctx, std::int64_t chunk);
    const void* ctx;
    std::int64_t num_chunks;
    bool pinned;  // Chunk i on thread i, the caller being 0.
  };

  std::int64_t NumChunks(std::int64_t n, std::int64_t grain) const;
  void Run(const Job& job);
  void CheckPinned(std::int64_t n) const;
  void WorkOn(const Job& job, int thread);
  void WorkerLoop(int thread);

  // The next chunk of a thread's share, on a cache line of its own.
  struct alignas(64) Share {
    std::atomic<std::int64_t> next{0};
  };
  // The first chunk of the share of thread `thread`.
  std::int64_t ShareBegin(const Job& job, int thread) const {
    return job.num_chunks * thread / num_threads();
  }

  const std::chrono::microseconds spin_;
  std::vector<std::thread> workers_;
  std::mutex call_mutex_;  // Serializes concurrent Run calls.
  std::mutex sleep_mutex_;
  std::condition_variable start_cv_;
  std::atomic<const Job*> job_{nullptr};
  std::atomic<std::uint64_t> generation_{0};  // Bumped once per job; workers wait for a change.
  std::atomic<int> pending_workers_{0};       // Workers that have not yet left the current job.
  std::atomic<int> sleeping_workers_{0};
  std::atomic<bool> stop_{false};
  std::vector<Share> shares_;  // One per thread.
};

// ThreadPool::Default().ParallelFor(...).
template <class Fn>
void ParallelFor(std::int64_t begin, std::int64_t end, std::int64_t grain, Fn&& fn) {
  ThreadPool::Default().ParallelFor(begin, end, grain, std::forward<Fn>(fn));
}

}  // namespace rml

#endif  // RML_CORE_THREAD_POOL_H_

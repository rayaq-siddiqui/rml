#include <cstdio>
#include <cstdlib>
#include <vector>

#include "examples/serving/serving.h"

int main(int argc, char** argv) {
  using rml::examples::Scheduler;
  std::uint64_t seed = 0;
  if (argc > 1) seed = std::strtoull(argv[1], nullptr, 10);

  std::printf("one-shot requests, batch cost 2 ms + 0.1 ms per request:\n");
  const struct {
    const char* name;
    rml::examples::BatchingPolicy policy;
  } policies[] = {
      {"no batching", {1, 0}},
      {"batch <= 32, no wait", {32, 0}},
      {"batch <= 32, wait 5 ms", {32, 5}},
  };
  for (const double rate_per_s : {200.0, 450.0, 2000.0, 8000.0}) {
    const std::vector<double> arrivals =
        rml::examples::PoissonArrivals(20000, rate_per_s / 1000, seed);
    std::printf(" %5.0f requests/s\n", rate_per_s);
    for (const auto& p : policies) {
      const auto r = rml::examples::SimulateOneShot(arrivals, p.policy, {});
      std::printf("   %-24s served %6.0f/s  mean batch %5.1f  p50 %8.1f ms  p99 %8.1f ms\n", p.name,
                  r.throughput_per_s, r.mean_batch, r.latency.p50_ms, r.latency.p99_ms);
    }
  }

  std::printf("text generation, 16 slots, step cost 10 ms + 0.5 ms per slot, mean 100 tokens:\n");
  for (const double rate_per_s : {2.0, 5.0, 8.0}) {
    const auto requests =
        rml::examples::MakeGenerationRequests(2000, rate_per_s / 1000, 100, 1000, seed);
    std::printf(" %4.0f requests/s\n", rate_per_s);
    for (const Scheduler s : {Scheduler::kStatic, Scheduler::kContinuous}) {
      const auto r = rml::examples::SimulateGeneration(requests, s, 16, {});
      std::printf(
          "   %-11s %6.0f tokens/s  %4.1f decoding per step  first token p50 %7.2f s  "
          "latency p50 %7.2f s  p99 %7.2f s\n",
          s == Scheduler::kStatic ? "static" : "continuous", r.tokens_per_s, r.mean_active,
          r.time_to_first_token.p50_ms / 1000, r.latency.p50_ms / 1000, r.latency.p99_ms / 1000);
    }
  }
  return 0;
}

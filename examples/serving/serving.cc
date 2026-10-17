#include "examples/serving/serving.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "rml/core/check.h"
#include "rml/random/philox.h"

namespace rml::examples {

double Quantile(std::vector<double> values, double q) {
  RML_CHECK(!values.empty() && q >= 0 && q <= 1, "need values and q in [0, 1]");
  std::sort(values.begin(), values.end());
  const double position = q * static_cast<double>(values.size() - 1);
  const auto lo = static_cast<std::size_t>(position);
  const std::size_t hi = std::min(lo + 1, values.size() - 1);
  return values[lo] + (position - static_cast<double>(lo)) * (values[hi] - values[lo]);
}

LatencySummary Summarize(const std::vector<double>& latencies_ms) {
  LatencySummary s;
  s.p50_ms = Quantile(latencies_ms, 0.5);
  s.p99_ms = Quantile(latencies_ms, 0.99);
  for (const double l : latencies_ms) s.mean_ms += l / static_cast<double>(latencies_ms.size());
  return s;
}

std::vector<double> PoissonArrivals(std::int64_t n, double rate_per_ms, std::uint64_t seed) {
  RML_CHECK(n > 0 && rate_per_ms > 0, "need requests and a positive rate");
  random::Generator gen(seed, /*stream=*/65);
  std::vector<double> arrivals(static_cast<std::size_t>(n));
  double t = 0;
  for (double& a : arrivals) {
    t += -std::log(1 - gen.NextDouble()) / rate_per_ms;
    a = t;
  }
  return arrivals;
}

OneShotResult SimulateOneShot(const std::vector<double>& arrivals_ms, const BatchingPolicy& policy,
                              const BatchCost& cost) {
  RML_CHECK(!arrivals_ms.empty() && policy.max_batch >= 1 && policy.max_wait_ms >= 0,
            "need requests and a valid policy");
  const std::size_t n = arrivals_ms.size();
  OneShotResult result;
  result.latencies_ms.resize(n);
  const auto max_batch = static_cast<std::size_t>(policy.max_batch);
  double free_at = 0;  // When the server finishes its current batch.
  std::size_t next = 0, batches = 0;
  while (next < n) {
    // The batch closes when it is full or its oldest request has waited
    // max_wait, but never before the server is free.
    const double full = next + max_batch <= n ? arrivals_ms[next + max_batch - 1]
                                              : std::numeric_limits<double>::infinity();
    const double close = std::max(free_at, std::min(arrivals_ms[next] + policy.max_wait_ms, full));
    std::size_t end = next;
    while (end < n && end - next < max_batch && arrivals_ms[end] <= close) ++end;
    const double done =
        close + cost.fixed_ms + cost.per_request_ms * static_cast<double>(end - next);
    for (std::size_t i = next; i < end; ++i) result.latencies_ms[i] = done - arrivals_ms[i];
    free_at = done;
    next = end;
    ++batches;
  }
  result.latency = Summarize(result.latencies_ms);
  result.throughput_per_s = 1000.0 * static_cast<double>(n) / free_at;
  result.mean_batch = static_cast<double>(n) / static_cast<double>(batches);
  return result;
}

std::vector<GenerationRequest> MakeGenerationRequests(std::int64_t n, double rate_per_ms,
                                                      double mean_tokens, int max_tokens,
                                                      std::uint64_t seed) {
  RML_CHECK(mean_tokens >= 1 && max_tokens >= 1, "need at least one token");
  const std::vector<double> arrivals = PoissonArrivals(n, rate_per_ms, seed);
  random::Generator gen(seed, /*stream=*/66);
  const double stop = 1 / mean_tokens;  // Chance each token is the last.
  std::vector<GenerationRequest> requests;
  for (const double a : arrivals) {
    const double u = 1 - gen.NextDouble();
    const double draw = std::ceil(std::log(u) / std::log1p(-std::min(stop, 1 - 1e-12)));
    requests.push_back(
        {a, static_cast<int>(std::clamp(draw, 1.0, static_cast<double>(max_tokens)))});
  }
  return requests;
}

GenerationResult SimulateGeneration(const std::vector<GenerationRequest>& requests,
                                    Scheduler scheduler, int slots, const DecodeCost& cost) {
  RML_CHECK(!requests.empty() && slots >= 1, "need requests and a slot");
  struct Active {
    std::size_t request;
    int remaining;
  };
  const std::size_t n = requests.size();
  std::vector<double> latency(n), first_token(n);
  std::vector<Active> active;
  std::size_t next = 0, finished = 0;
  std::int64_t tokens = 0, active_steps = 0;
  double now = 0;
  GenerationResult result;
  while (finished < n) {
    const bool may_admit = scheduler == Scheduler::kContinuous || active.empty();
    if (may_admit) {
      if (active.empty() && next < n) now = std::max(now, requests[next].arrival_ms);
      while (next < n && active.size() < static_cast<std::size_t>(slots) &&
             requests[next].arrival_ms <= now) {
        active.push_back({next, requests[next].tokens});
        ++next;
      }
    }
    const double step = cost.fixed_ms + cost.per_request_ms * static_cast<double>(active.size());
    now += step;
    ++result.steps;
    for (Active& a : active) {
      if (a.remaining == 0) continue;  // Padding in a static batch.
      ++active_steps;
      if (a.remaining == requests[a.request].tokens)
        first_token[a.request] = now - requests[a.request].arrival_ms;
      ++tokens;
      if (--a.remaining == 0) {
        latency[a.request] = now - requests[a.request].arrival_ms;
        ++finished;
      }
    }
    if (scheduler == Scheduler::kContinuous) {
      std::erase_if(active, [](const Active& a) { return a.remaining == 0; });
    } else if (std::all_of(active.begin(), active.end(),
                           [](const Active& a) { return a.remaining == 0; })) {
      active.clear();
    }
  }
  result.latency = Summarize(latency);
  result.time_to_first_token = Summarize(first_token);
  result.tokens_per_s = 1000.0 * static_cast<double>(tokens) / now;
  result.mean_active = static_cast<double>(active_steps) / static_cast<double>(result.steps);
  return result;
}

}  // namespace rml::examples

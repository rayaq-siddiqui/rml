#ifndef EXAMPLES_SERVING_SERVING_H_
#define EXAMPLES_SERVING_SERVING_H_

// Model serving: how a server batches requests, simulated event by event,
// and what batching does to throughput and to the latency users see.
// https://rayaq.ca/ml-models/model-serving
//
// Running a model on a batch costs a fixed overhead (reading the weights,
// launching the kernels) plus a smaller amount per request, so batching
// raises the most requests a server can finish per second, but each
// request may wait for the batch to form. Requests arrive at random
// (a Poisson process) and every latency counts the time spent queued.
//
// Part 1, one-shot requests (a classifier, an embedding model): a batch
// costs 2 ms + 0.1 ms per request. With no batching the server finishes
// at most 1 / 2.1 ms, about 476 requests a second. Dynamic batching starts
// a batch when `max_batch` requests are waiting or the oldest has waited
// `max_wait`, whichever comes first.
//
// Part 2, text generation: each request decodes a random number of tokens,
// one per step, and a decode step costs 10 ms + 0.5 ms per active request
// (decoding is bound by reading the weights, once per step for the whole
// batch). Static batching admits up to `slots` requests and runs until the
// longest finishes, so slots freed by short answers sit idle (and still
// cost their share of each step, as padding) and new requests wait for the
// whole batch. Continuous batching admits waiting
// requests into free slots at every step.
//
// Prefill is left out, so the first token comes one step after admission.
//
// RESULTS (seeds 0-3 agree within a few percent; seed 0 shown): at 200
// requests a second every policy keeps p99 under 8 ms, and waiting 5 ms
// for a batch only adds latency. At 450 a second, just under the unbatched
// capacity, the queue makes the unbatched p99 73 ms against 4 ms for
// batches of up to 32 with no wait. At 2000 a second the unbatched server
// falls behind and its latency grows without bound (p50 16 s by the end of
// 20000 requests) while batching serves them all with p99 under 9 ms; at
// 8000 a second, past the 6150 a second that full batches of 32 can
// reach, both batching policies are saturated too. For generation with 16
// slots and outputs of 100 tokens on average, static batching tops out
// near 260 tokens a second, with fewer than 5 requests decoding per step
// because each batch waits for its longest answer, and is overloaded
// already at 5 requests a second (p50 latency over 140 s). Continuous
// batching serves 8 requests a second, about 790 tokens a second with 13
// decoding per step, at a p50 latency of 1.6 s, and its first token comes
// within a step or two instead of after the previous batch.

#include <cstdint>
#include <vector>

namespace rml::examples {

struct LatencySummary {
  double p50_ms = 0;
  double p99_ms = 0;
  double mean_ms = 0;
};

// Quantile q in [0, 1] by linear interpolation between order statistics.
double Quantile(std::vector<double> values, double q);
LatencySummary Summarize(const std::vector<double>& latencies_ms);

// Arrival times in ms of `n` requests at `rate_per_ms`, starting near 0.
std::vector<double> PoissonArrivals(std::int64_t n, double rate_per_ms, std::uint64_t seed);

struct BatchingPolicy {
  int max_batch = 1;
  double max_wait_ms = 0;
};

struct BatchCost {
  double fixed_ms = 2.0;
  double per_request_ms = 0.1;
};

struct OneShotResult {
  LatencySummary latency;
  double throughput_per_s = 0;  // Completed requests over the makespan.
  double mean_batch = 0;
  std::vector<double> latencies_ms;  // In arrival order.
};

OneShotResult SimulateOneShot(const std::vector<double>& arrivals_ms, const BatchingPolicy& policy,
                              const BatchCost& cost);

struct DecodeCost {
  double fixed_ms = 10.0;
  double per_request_ms = 0.5;
};

struct GenerationRequest {
  double arrival_ms = 0;
  int tokens = 1;
};

// Poisson arrivals with geometric output lengths of the given mean, at
// least 1 and at most `max_tokens`.
std::vector<GenerationRequest> MakeGenerationRequests(std::int64_t n, double rate_per_ms,
                                                      double mean_tokens, int max_tokens,
                                                      std::uint64_t seed);

enum class Scheduler { kStatic, kContinuous };

struct GenerationResult {
  LatencySummary latency;  // Arrival to last token.
  LatencySummary time_to_first_token;
  double tokens_per_s = 0;
  double mean_active = 0;  // Requests decoding per step.
  std::int64_t steps = 0;
};

GenerationResult SimulateGeneration(const std::vector<GenerationRequest>& requests,
                                    Scheduler scheduler, int slots, const DecodeCost& cost);

}  // namespace rml::examples

#endif  // EXAMPLES_SERVING_SERVING_H_

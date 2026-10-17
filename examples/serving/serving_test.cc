#include "examples/serving/serving.h"

#include <vector>

#include "gtest/gtest.h"

namespace rml::examples {
namespace {

TEST(QuantileTest, InterpolatesOrderStatistics) {
  EXPECT_DOUBLE_EQ(Quantile({3, 1, 2}, 0.5), 2);
  EXPECT_DOUBLE_EQ(Quantile({1, 2, 3, 4}, 0.5), 2.5);
  EXPECT_DOUBLE_EQ(Quantile({1, 2, 3, 4}, 0), 1);
  EXPECT_DOUBLE_EQ(Quantile({1, 2, 3, 4}, 1), 4);
  EXPECT_DOUBLE_EQ(Quantile({0, 10}, 0.99), 9.9);
}

TEST(PoissonArrivalsTest, MeanGapIsTheInverseRate) {
  const std::vector<double> arrivals = PoissonArrivals(20000, 0.5, 3);
  for (std::size_t i = 1; i < arrivals.size(); ++i) EXPECT_GT(arrivals[i], arrivals[i - 1]);
  EXPECT_NEAR(arrivals.back() / 20000, 2.0, 0.06);
}

TEST(SimulateOneShotTest, WithoutBatchingRequestsQueue) {
  const OneShotResult r = SimulateOneShot({0, 1, 10}, {.max_batch = 1}, {2, 0.1});
  ASSERT_EQ(r.latencies_ms.size(), 3u);
  EXPECT_DOUBLE_EQ(r.latencies_ms[0], 2.1);
  EXPECT_DOUBLE_EQ(r.latencies_ms[1], 3.2);  // Starts when the first finishes.
  EXPECT_DOUBLE_EQ(r.latencies_ms[2], 2.1);
  EXPECT_DOUBLE_EQ(r.mean_batch, 1);
}

TEST(SimulateOneShotTest, BatchClosesAfterMaxWait) {
  const OneShotResult r = SimulateOneShot({0, 1, 10}, {.max_batch = 4, .max_wait_ms = 5}, {2, 0.1});
  EXPECT_DOUBLE_EQ(r.latencies_ms[0], 7.2);
  EXPECT_DOUBLE_EQ(r.latencies_ms[1], 6.2);
  EXPECT_NEAR(r.latencies_ms[2], 7.1, 1e-9);  // Alone, so it waits out max_wait.
  EXPECT_DOUBLE_EQ(r.mean_batch, 1.5);
}

TEST(SimulateOneShotTest, BatchClosesWhenFull) {
  const OneShotResult r = SimulateOneShot({0, 1, 2}, {.max_batch = 2, .max_wait_ms = 50}, {2, 0.1});
  EXPECT_DOUBLE_EQ(r.latencies_ms[0], 3.2);
  EXPECT_DOUBLE_EQ(r.latencies_ms[1], 2.2);
  EXPECT_NEAR(r.latencies_ms[2], 52.1, 1e-9);
}

TEST(SimulateOneShotTest, BatchingRaisesCapacity) {
  const std::vector<double> arrivals = PoissonArrivals(5000, 2.0, 0);
  const OneShotResult single = SimulateOneShot(arrivals, {.max_batch = 1}, {});
  const OneShotResult batched = SimulateOneShot(arrivals, {.max_batch = 32}, {});
  EXPECT_NEAR(single.throughput_per_s, 1000 / 2.1, 1);
  EXPECT_NEAR(batched.throughput_per_s, 2000, 60);
  EXPECT_LT(batched.latency.p99_ms, 10);
  EXPECT_GT(single.latency.p50_ms, 1000);
}

TEST(SimulateGenerationTest, OneRequestDecodesOneTokenPerStep) {
  for (const Scheduler s : {Scheduler::kStatic, Scheduler::kContinuous}) {
    const GenerationResult r = SimulateGeneration({{.arrival_ms = 0, .tokens = 5}}, s, 4, {});
    EXPECT_DOUBLE_EQ(r.latency.p50_ms, 52.5);
    EXPECT_DOUBLE_EQ(r.time_to_first_token.p50_ms, 10.5);
    EXPECT_EQ(r.steps, 5);
  }
}

TEST(SimulateGenerationTest, StaticWaitsForTheLongestContinuousRefills) {
  const std::vector<GenerationRequest> requests = {{0, 1}, {0, 3}, {1, 1}};
  const GenerationResult fixed = SimulateGeneration(requests, Scheduler::kStatic, 2, {});
  const GenerationResult rolling = SimulateGeneration(requests, Scheduler::kContinuous, 2, {});
  // Static: steps of 11 ms at 11, 22, 33 (the first request is padding
  // after step one), then the third request alone at 43.5.
  EXPECT_DOUBLE_EQ(fixed.latency.p99_ms, Quantile({11, 33, 42.5}, 0.99));
  EXPECT_EQ(fixed.steps, 4);
  // Continuous: the third request joins on step two, at 11 ms.
  EXPECT_DOUBLE_EQ(rolling.latency.p50_ms, 21);
  EXPECT_DOUBLE_EQ(rolling.latency.p99_ms, Quantile({11, 32.5, 21}, 0.99));
  EXPECT_EQ(rolling.steps, 3);
}

TEST(SimulateGenerationTest, ContinuousBatchingServesMoreTokens) {
  const auto requests = MakeGenerationRequests(400, 0.005, 100, 1000, 0);
  const GenerationResult fixed = SimulateGeneration(requests, Scheduler::kStatic, 16, {});
  const GenerationResult rolling = SimulateGeneration(requests, Scheduler::kContinuous, 16, {});
  EXPECT_GT(rolling.tokens_per_s, 1.5 * fixed.tokens_per_s);
  EXPECT_GT(rolling.mean_active, fixed.mean_active);
  EXPECT_LT(rolling.latency.p50_ms, fixed.latency.p50_ms);
}

TEST(MakeGenerationRequestsTest, GeometricLengths) {
  const auto requests = MakeGenerationRequests(20000, 1, 100, 1000, 1);
  double total = 0;
  for (const auto& r : requests) {
    EXPECT_GE(r.tokens, 1);
    EXPECT_LE(r.tokens, 1000);
    total += r.tokens;
  }
  EXPECT_NEAR(total / 20000, 100, 3);
}

}  // namespace
}  // namespace rml::examples

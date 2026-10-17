#include "examples/distributed/distributed.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/thread_pool.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

std::vector<std::int64_t> FirstRows(std::int64_t n) {
  std::vector<std::int64_t> rows;
  for (std::int64_t i = 0; i < n; ++i) rows.push_back(i);
  return rows;
}

TEST(LossAndGradientTest, MatchesCentralDifferences) {
  const MlpShape shape{.inputs = 5, .hidden = 7, .classes = 3};
  const Dataset data = MakeDataset(shape, 16, 0);
  std::vector<float> params = InitParameters(shape, 1);
  const std::vector<std::int64_t> rows = FirstRows(16);
  std::vector<float> gradient;
  LossAndGradient(shape, params, data, rows, &gradient);
  ASSERT_EQ(static_cast<std::int64_t>(gradient.size()), ParameterCount(shape));
  for (std::size_t i = 0; i < params.size(); ++i) {
    const float saved = params[i];
    const float h = 1e-3f;
    params[i] = saved + h;
    const double plus = LossAndGradient(shape, params, data, rows, nullptr);
    params[i] = saved - h;
    const double minus = LossAndGradient(shape, params, data, rows, nullptr);
    params[i] = saved;
    // Float arithmetic and ReLU kinks bound the agreement.
    EXPECT_NEAR(gradient[i], (plus - minus) / (2 * h), 2e-3) << "parameter " << i;
  }
}

class RingAllReduceTest : public ::testing::TestWithParam<std::pair<int, int>> {};

TEST_P(RingAllReduceTest, AveragesEveryBuffer) {
  const auto [workers, n] = GetParam();
  random::Generator gen(7, 0);
  std::vector<std::vector<float>> buffers(static_cast<std::size_t>(workers));
  std::vector<double> mean(static_cast<std::size_t>(n), 0.0);
  for (auto& b : buffers) {
    for (int i = 0; i < n; ++i) {
      b.push_back(gen.NextNormal());
      mean[static_cast<std::size_t>(i)] += static_cast<double>(b.back()) / workers;
    }
  }
  ThreadPool pool(4);
  const std::int64_t sent = RingAllReduce(buffers, pool);
  for (const auto& b : buffers) {
    for (int i = 0; i < n; ++i)
      EXPECT_NEAR(b[static_cast<std::size_t>(i)], mean[static_cast<std::size_t>(i)], 1e-5);
  }
  // Each of the 2 (K - 1) steps sends about one chunk of N / K values.
  EXPECT_NEAR(static_cast<double>(sent), 2.0 * (workers - 1) * n / workers, 2.0 * workers);
}

INSTANTIATE_TEST_SUITE_P(Shapes, RingAllReduceTest,
                         ::testing::Values(std::pair{1, 10}, std::pair{2, 10}, std::pair{3, 10},
                                           std::pair{4, 1000}, std::pair{5, 3}, std::pair{7, 101},
                                           std::pair{8, 64}));

TEST(TrainTest, SplittingTheBatchTrainsTheSameModel) {
  const Problem problem = MakeProblem(2048, 512, 0);
  TrainOptions one{.workers = 1, .per_worker_batch = 64, .epochs = 2};
  TrainOptions four{.workers = 4, .per_worker_batch = 16, .epochs = 2};
  const TrainResult a = Train(problem, one);
  const TrainResult b = Train(problem, four);
  EXPECT_EQ(a.steps, b.steps);
  EXPECT_EQ(b.replica_divergence, 0);
  ASSERT_EQ(a.params.size(), b.params.size());
  for (std::size_t i = 0; i < a.params.size(); ++i) EXPECT_NEAR(a.params[i], b.params[i], 1e-4);
  EXPECT_EQ(a.values_sent_per_worker, 0);
  EXPECT_GT(b.values_sent_per_worker, 0);
}

TEST(TrainTest, LearnsTheTeacher) {
  const Problem problem = MakeProblem(8192, 2048, 1);
  const TrainResult r = Train(problem, {.workers = 4, .per_worker_batch = 32, .epochs = 4});
  EXPECT_GT(r.test_accuracy, 0.85);
}

TEST(TrainTest, LocalSgdSendsLessAndEndsInAgreement) {
  const Problem problem = MakeProblem(4096, 1024, 2);
  const TrainResult sync = Train(problem, {.workers = 4, .per_worker_batch = 32, .epochs = 2});
  const TrainResult local =
      Train(problem, {.workers = 4, .per_worker_batch = 32, .epochs = 2, .sync_every = 8});
  EXPECT_EQ(local.replica_divergence, 0);
  EXPECT_LT(local.values_sent_per_worker * 6, sync.values_sent_per_worker);
  EXPECT_GT(local.test_accuracy, sync.test_accuracy - 0.05);
}

}  // namespace
}  // namespace rml::examples

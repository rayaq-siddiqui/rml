#include "examples/rl/gridworld.h"

#include <cstddef>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

namespace rml::examples {
namespace {

constexpr int kUp = 0;
constexpr int kRight = 1;
constexpr int kDown = 2;
constexpr int kLeft = 3;

// The shortest path: up, eleven steps right along the cliff edge, down.
constexpr float kOptimalReturn = -13;

float MeanOfLast(const std::vector<float>& values, std::size_t count) {
  return std::accumulate(values.end() - static_cast<std::ptrdiff_t>(count), values.end(), 0.0f) /
         static_cast<float>(count);
}

// Visits to the cells right above the cliff.
int EdgeVisits(const std::vector<int>& path) {
  int visits = 0;
  for (const int state : path) {
    const int column = state % kCliffColumns;
    if (state / kCliffColumns == kCliffRows - 2 && column > 0 && column < kCliffColumns - 1) {
      ++visits;
    }
  }
  return visits;
}

TEST(CliffWalkingTest, StepsMovesFallsAndFinishes) {
  const CliffStep up = CliffWalking::Step(CliffWalking::kStart, kUp);
  EXPECT_EQ(up.next_state, CliffWalking::kStart - kCliffColumns);
  EXPECT_FLOAT_EQ(up.reward, -1);
  EXPECT_FALSE(up.done);

  const CliffStep fall = CliffWalking::Step(CliffWalking::kStart, kRight);
  EXPECT_EQ(fall.next_state, CliffWalking::kStart);
  EXPECT_FLOAT_EQ(fall.reward, -100);
  EXPECT_FALSE(fall.done);

  EXPECT_EQ(CliffWalking::Step(CliffWalking::kStart, kLeft).next_state, CliffWalking::kStart);
  EXPECT_EQ(CliffWalking::Step(CliffWalking::kStart, kDown).next_state, CliffWalking::kStart);
  EXPECT_EQ(CliffWalking::Step(0, kUp).next_state, 0);

  const CliffStep finish = CliffWalking::Step(CliffWalking::kGoal - kCliffColumns, kDown);
  EXPECT_EQ(finish.next_state, CliffWalking::kGoal);
  EXPECT_TRUE(finish.done);
}

TEST(ValueIterationTest, FindsTheShortestPath) {
  const QTable q = ValueIteration();
  std::vector<int> path;
  EXPECT_FLOAT_EQ(GreedyReturn(q, &path), kOptimalReturn);
  EXPECT_EQ(path.size(), 14u);
  EXPECT_EQ(path.back(), CliffWalking::kGoal);
  // V(start) is the optimal return; stepping right into the cliff costs 100
  // and restarts.
  EXPECT_FLOAT_EQ(q[CliffWalking::kStart][kUp], kOptimalReturn);
  EXPECT_FLOAT_EQ(q[CliffWalking::kStart][kRight], -100 + kOptimalReturn);
}

TEST(TdTest, QLearningTakesTheCliffEdgeAndSarsaTheSafePath) {
  const TdResult q_learning = TrainTd(TdMethod::kQLearning, {});
  const TdResult sarsa = TrainTd(TdMethod::kSarsa, {});

  std::vector<int> q_path;
  std::vector<int> sarsa_path;
  EXPECT_FLOAT_EQ(GreedyReturn(q_learning.q, &q_path), kOptimalReturn);
  EXPECT_EQ(EdgeVisits(q_path), kCliffColumns - 2);  // Right along the edge.
  const float sarsa_return = GreedyReturn(sarsa.q, &sarsa_path);
  EXPECT_EQ(sarsa_path.back(), CliffWalking::kGoal);
  EXPECT_LT(sarsa_return, kOptimalReturn);
  EXPECT_GE(sarsa_return, -17.0f);
  EXPECT_EQ(EdgeVisits(sarsa_path), 0);  // At least a row away.

  // While exploring, Q-learning's edge path sends it off the cliff now and
  // then, so SARSA earns more per episode.
  EXPECT_GT(MeanOfLast(sarsa.episode_returns, 200), MeanOfLast(q_learning.episode_returns, 200));
}

TEST(TdTest, QLearningConvergesToTheOptimalValues) {
  const QTable optimal = ValueIteration();
  const TdResult result =
      TrainTd(TdMethod::kQLearning, {.episodes = 5000, .alpha = 0.1f, .epsilon = 0.5f});
  // Along the optimal path, which an off-policy learner visits often.
  for (int column = 0; column < kCliffColumns; ++column) {
    const auto state = static_cast<std::size_t>((kCliffRows - 2) * kCliffColumns + column);
    const int best = column == kCliffColumns - 1 ? kDown : kRight;
    EXPECT_NEAR(result.q[state][best], optimal[state][best], 0.5f) << column;
  }
}

}  // namespace
}  // namespace rml::examples

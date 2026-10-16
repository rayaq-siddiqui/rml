#ifndef EXAMPLES_RL_GRIDWORLD_H_
#define EXAMPLES_RL_GRIDWORLD_H_

// Tabular reinforcement learning on cliff walking (Sutton and Barto, Example
// 6.6): value iteration with the model, and Q-learning and SARSA from
// experience alone.
// https://rayaq.ca/ml-models/reinforcement-learning
//
// The grid is 4 rows by 12 columns. The agent starts bottom left and the
// episode ends bottom right; the cells between them on the bottom row are a
// cliff. Each move costs -1, stepping into the cliff costs -100 and sends the
// agent back to the start, and moves off the grid leave it in place.
//
// Q-learning updates toward max_a Q(s', a), the value of acting greedily,
// so it learns the optimal path along the cliff edge even though its own
// epsilon-greedy steps sometimes fall off. SARSA updates toward Q(s', a') for
// the action it actually takes next, so it learns the value of the
// exploring policy and prefers the safer path one row further up.

#include <array>
#include <cstdint>
#include <vector>

namespace rml::examples {

inline constexpr int kCliffRows = 4;
inline constexpr int kCliffColumns = 12;
inline constexpr int kCliffStates = kCliffRows * kCliffColumns;
inline constexpr int kCliffActions = 4;  // Up, right, down, left.

struct CliffStep {
  int next_state;
  float reward;
  bool done;
};

class CliffWalking {
 public:
  static constexpr int kStart = (kCliffRows - 1) * kCliffColumns;
  static constexpr int kGoal = kCliffRows * kCliffColumns - 1;

  // The deterministic transition from `state` under `action`.
  static CliffStep Step(int state, int action);
};

using QTable = std::vector<std::array<float, kCliffActions>>;

// Bellman optimality backups V(s) = max_a [r + gamma V(s')] until no value
// moves by more than `tolerance`; returns the optimal Q.
QTable ValueIteration(float gamma = 1.0f, float tolerance = 1e-6f);

enum class TdMethod { kQLearning, kSarsa };

struct TdOptions {
  std::int64_t episodes = 1000;
  float alpha = 0.5f;    // Step size.
  float epsilon = 0.1f;  // Exploration rate of the behaviour policy.
  float gamma = 1.0f;
  std::uint64_t seed = 0;
};

struct TdResult {
  QTable q;
  std::vector<float> episode_returns;  // Under the epsilon-greedy policy.
};

TdResult TrainTd(TdMethod method, const TdOptions& options);

// The return of following argmax_a q(s, a) from the start, giving up after
// `max_steps` moves; the visited states go to `path` when non-null.
float GreedyReturn(const QTable& q, std::vector<int>* path = nullptr, int max_steps = 100);

}  // namespace rml::examples

#endif  // EXAMPLES_RL_GRIDWORLD_H_

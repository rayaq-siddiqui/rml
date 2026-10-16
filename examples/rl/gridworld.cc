#include "examples/rl/gridworld.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rml/random/philox.h"

namespace rml::examples {
namespace {

constexpr std::array<int, kCliffActions> kRowDelta = {-1, 0, 1, 0};
constexpr std::array<int, kCliffActions> kColumnDelta = {0, 1, 0, -1};

std::size_t Index(int state) { return static_cast<std::size_t>(state); }

int Greedy(const std::array<float, kCliffActions>& values) {
  return static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
}

// Greedy with random tie-breaking, else a uniform action with probability
// epsilon. Ties matter early on, when every Q is still zero.
int EpsilonGreedy(const std::array<float, kCliffActions>& values, float epsilon,
                  random::Generator& gen) {
  if (gen.NextFloat() < epsilon) return static_cast<int>(gen.UniformInt(kCliffActions));
  const float best = *std::max_element(values.begin(), values.end());
  std::array<int, kCliffActions> ties{};
  std::uint64_t count = 0;
  for (int a = 0; a < kCliffActions; ++a) {
    if (values[static_cast<std::size_t>(a)] == best) ties[count++] = a;
  }
  return ties[gen.UniformInt(count)];
}

}  // namespace

CliffStep CliffWalking::Step(int state, int action) {
  const int row = std::clamp(state / kCliffColumns + kRowDelta[Index(action)], 0, kCliffRows - 1);
  const int column =
      std::clamp(state % kCliffColumns + kColumnDelta[Index(action)], 0, kCliffColumns - 1);
  const int next = row * kCliffColumns + column;
  if (row == kCliffRows - 1 && column > 0 && column < kCliffColumns - 1) {
    return {kStart, -100.0f, false};
  }
  return {next, -1.0f, next == kGoal};
}

QTable ValueIteration(float gamma, float tolerance) {
  std::vector<float> v(kCliffStates, 0.0f);
  QTable q(kCliffStates);
  for (float change = tolerance + 1; change > tolerance;) {
    change = 0;
    for (int s = 0; s < kCliffStates; ++s) {
      if (s == CliffWalking::kGoal) continue;
      for (int a = 0; a < kCliffActions; ++a) {
        const CliffStep step = CliffWalking::Step(s, a);
        q[Index(s)][Index(a)] = step.reward + (step.done ? 0 : gamma * v[Index(step.next_state)]);
      }
      const float best = q[Index(s)][Index(Greedy(q[Index(s)]))];
      change = std::max(change, std::abs(best - v[Index(s)]));
      v[Index(s)] = best;
    }
  }
  return q;
}

TdResult TrainTd(TdMethod method, const TdOptions& options) {
  random::Generator gen(options.seed, /*stream=*/14);
  TdResult result{QTable(kCliffStates), {}};
  QTable& q = result.q;
  for (std::int64_t episode = 0; episode < options.episodes; ++episode) {
    int state = CliffWalking::kStart;
    int action = EpsilonGreedy(q[Index(state)], options.epsilon, gen);
    float episode_return = 0;
    for (bool done = false; !done;) {
      const CliffStep step = CliffWalking::Step(state, action);
      episode_return += step.reward;
      done = step.done;
      const int next_action = EpsilonGreedy(q[Index(step.next_state)], options.epsilon, gen);
      float bootstrap = 0;
      if (!done) {
        const std::array<float, kCliffActions>& next = q[Index(step.next_state)];
        bootstrap =
            method == TdMethod::kQLearning ? next[Index(Greedy(next))] : next[Index(next_action)];
      }
      float& value = q[Index(state)][Index(action)];
      value += options.alpha * (step.reward + options.gamma * bootstrap - value);
      state = step.next_state;
      action = next_action;
    }
    result.episode_returns.push_back(episode_return);
  }
  return result;
}

float GreedyReturn(const QTable& q, std::vector<int>* path, int max_steps) {
  int state = CliffWalking::kStart;
  float total = 0;
  if (path != nullptr) path->assign(1, state);
  for (int t = 0; t < max_steps; ++t) {
    const CliffStep step = CliffWalking::Step(state, Greedy(q[Index(state)]));
    total += step.reward;
    state = step.next_state;
    if (path != nullptr) path->push_back(state);
    if (step.done) break;
  }
  return total;
}

}  // namespace rml::examples

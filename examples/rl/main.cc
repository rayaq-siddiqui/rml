// Cliff walking with value iteration, Q-learning and SARSA; prints each
// method's greedy path and its average return while exploring.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "examples/rl/gridworld.h"

namespace {

using rml::examples::CliffWalking;
using rml::examples::kCliffColumns;
using rml::examples::kCliffRows;
using rml::examples::QTable;

void PrintPath(const char* name, const QTable& q) {
  std::vector<int> path;
  const float total = rml::examples::GreedyReturn(q, &path);
  std::vector<std::string> grid(kCliffRows, std::string(kCliffColumns, '.'));
  for (int column = 1; column < kCliffColumns - 1; ++column) grid[kCliffRows - 1][column] = 'C';
  for (const int state : path) grid[state / kCliffColumns][state % kCliffColumns] = '*';
  grid[kCliffRows - 1][0] = 'S';
  grid[kCliffRows - 1][kCliffColumns - 1] = 'G';
  std::printf("%s: greedy return %.0f\n", name, total);
  for (const std::string& row : grid) std::printf("  %s\n", row.c_str());
}

float MeanOfLast(const std::vector<float>& values, std::size_t count) {
  return std::accumulate(values.end() - static_cast<std::ptrdiff_t>(count), values.end(), 0.0f) /
         static_cast<float>(count);
}

}  // namespace

int main(int argc, char** argv) {
  rml::examples::TdOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.episodes = std::strtoll(argv[2], nullptr, 10);

  PrintPath("value iteration", rml::examples::ValueIteration());
  for (const auto& [name, method] : {std::pair{"Q-learning", rml::examples::TdMethod::kQLearning},
                                     std::pair{"SARSA", rml::examples::TdMethod::kSarsa}}) {
    const rml::examples::TdResult result = rml::examples::TrainTd(method, options);
    PrintPath(name, result.q);
    std::printf("  mean return over the last 100 episodes while exploring: %.1f\n",
                MeanOfLast(result.episode_returns, 100));
  }
  return 0;
}

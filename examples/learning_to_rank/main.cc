#include <cstdio>
#include <cstdlib>

#include "examples/learning_to_rank/learning_to_rank.h"

int main(int argc, char** argv) {
  rml::examples::LearningToRankOptions options;
  if (argc > 1) options.data.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.ranker.epochs = std::atoi(argv[2]);
  if (argc > 3) options.ranker.learning_rate = std::strtod(argv[3], nullptr);
  const rml::examples::LearningToRankResult result = rml::examples::CompareRankers(options);
  std::printf("%-24s %8s %8s %9s   weights on x0, x1\n", "objective", "ndcg@5", "ndcg", "pair acc");
  for (const auto& ranker : result.rankers) {
    std::printf("%-24s %8.3f %8.3f %9.3f   %.3f, %.3f\n", ranker.name.c_str(),
                ranker.test.ndcg_at_5, ranker.test.ndcg, ranker.test.pairwise_accuracy,
                ranker.weights[0], ranker.weights[1]);
  }
  return 0;
}

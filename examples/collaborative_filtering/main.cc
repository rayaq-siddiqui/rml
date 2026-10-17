#include <cstdio>
#include <cstdlib>

#include "examples/collaborative_filtering/collaborative_filtering.h"

int main(int argc, char** argv) {
  rml::examples::CollaborativeFilteringOptions options;
  if (argc > 1) options.data.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.data.density = std::strtof(argv[2], nullptr);
  if (argc > 3) options.factorization.rank = std::strtoll(argv[3], nullptr, 10);
  if (argc > 4) options.factorization.lambda = std::strtod(argv[4], nullptr);
  if (argc > 5) options.knn_k = std::strtoll(argv[5], nullptr, 10);
  if (argc > 6) options.knn_shrinkage = std::strtod(argv[6], nullptr);
  const rml::examples::CollaborativeFilteringResult result =
      rml::examples::CompareRecommenders(options);
  std::printf("%lld training and %lld held-out ratings; noise floor %.3f\n",
              static_cast<long long>(result.train_ratings),
              static_cast<long long>(result.test_ratings), options.data.noise);
  std::printf("%-24s %10s %10s\n", "predictor", "train rmse", "test rmse");
  for (const auto& score : result.scores) {
    std::printf("%-24s %10.3f %10.3f\n", score.name.c_str(), score.train_rmse, score.test_rmse);
  }
  return 0;
}

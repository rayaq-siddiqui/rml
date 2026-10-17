#include <cstdio>
#include <cstdlib>

#include "examples/causal_inference/causal_inference.h"

int main(int argc, char** argv) {
  rml::examples::CausalInferenceOptions options;
  if (argc > 1) options.data.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.data.confounding = std::strtod(argv[2], nullptr);
  if (argc > 3) options.data.nonlinearity = std::strtod(argv[3], nullptr);
  if (argc > 4) options.replicates = std::strtoll(argv[4], nullptr, 10);
  const rml::examples::CausalInferenceResult result = rml::examples::CompareEstimators(options);
  std::printf("True ATE %.2f; %lld replicates of %lld units; mean propensity spread %.2f\n\n",
              options.data.effect, static_cast<long long>(options.replicates),
              static_cast<long long>(options.data.units), result.propensity_spread);
  std::printf("%-34s %8s %8s %8s %8s\n", "estimator", "mean", "bias", "sd", "rmse");
  for (const auto& score : result.estimators) {
    std::printf("%-34s %8.3f %8.3f %8.3f %8.3f\n", score.name.c_str(), score.mean, score.bias,
                score.standard_deviation, score.rmse);
  }
  return 0;
}

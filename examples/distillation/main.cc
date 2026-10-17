#include <cstdio>
#include <cstdlib>

#include "examples/distillation/distillation.h"

int main(int argc, char** argv) {
  rml::examples::DistillationOptions options;
  if (argc > 1) {
    options.data.seed = std::strtoull(argv[1], nullptr, 10);
    options.training.seed = options.data.seed;
  }
  if (argc > 2) options.training.temperature = std::strtof(argv[2], nullptr);
  if (argc > 3) options.training.alpha = std::strtof(argv[3], nullptr);
  if (argc > 4) options.data.transfer_size = std::strtoll(argv[4], nullptr, 10);
  const rml::examples::DistillationResult result = rml::examples::CompareStudents(options);
  std::printf("%-24s %10s %9s %9s %9s\n", "model", "parameters", "accuracy", "vs Bayes", "test CE");
  const auto print = [](const rml::examples::ModelScore& s) {
    std::printf("%-24s %10lld %8.1f%% %8.1f%% %9.3f\n", s.name,
                static_cast<long long>(s.parameters), 100 * s.accuracy, 100 * s.bayes_agreement,
                s.cross_entropy);
  };
  print(result.bayes);
  for (const auto& model : result.models) print(model);
  std::printf("\ndistilled student accuracy by temperature:");
  for (const auto& t : result.sweep) std::printf("  T=%g %.1f%%", t.temperature, 100 * t.accuracy);
  std::printf("\n");
  return 0;
}

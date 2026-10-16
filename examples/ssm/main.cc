#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "examples/rnn/rnn.h"
#include "examples/ssm/ssm.h"

int main(int argc, char** argv) {
  rml::examples::SsmOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.length = std::strtoll(argv[2], nullptr, 10);
  if (argc > 3) options.epochs = std::strtoll(argv[3], nullptr, 10);
  if (argc > 4) options.lr = std::strtof(argv[4], nullptr);
  const rml::examples::SsmResult result = rml::examples::TrainSsm(options);
  for (std::size_t epoch = 0; epoch < result.epoch_loss.size(); ++epoch) {
    std::printf("epoch %zu  train mse %.5f\n", epoch + 1, result.epoch_loss[epoch]);
  }
  std::printf("test mse %.5f (predicting the mean: %.5f)\n", result.test_mse,
              rml::examples::kAddingBaselineMse);
  std::printf("learned decays:");
  for (const float a : result.decays) std::printf(" %.4f", a);
  std::printf("\n");
  return 0;
}

// Trains the MLP example and prints the loss per epoch and the accuracy.
//   bazel run --config=opt //examples/mlp -- [seed]

#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "examples/mlp/mlp.h"

int main(int argc, char** argv) {
  rml::examples::MlpOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  const rml::examples::MlpResult result = rml::examples::TrainMlp(options);
  for (std::size_t epoch = 0; epoch < result.epoch_loss.size(); ++epoch) {
    std::printf("epoch %zu  loss %.4f\n", epoch + 1, result.epoch_loss[epoch]);
  }
  std::printf("train accuracy %.4f\ntest accuracy  %.4f\n", result.train_accuracy,
              result.test_accuracy);
  return 0;
}

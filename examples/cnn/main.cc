// Trains the CNN and the MLP baseline and prints the loss and both accuracies.
//   bazel run --config=opt //examples/cnn -- [seed]

#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "examples/cnn/cnn.h"

int main(int argc, char** argv) {
  rml::examples::CnnOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  const rml::examples::CnnResult result = rml::examples::TrainCnnAndMlp(options);
  for (std::size_t epoch = 0; epoch < result.epoch_loss.size(); ++epoch) {
    std::printf("epoch %zu  cnn loss %.4f\n", epoch + 1, result.epoch_loss[epoch]);
  }
  std::printf("cnn test accuracy %.4f (%lld parameters)\n", result.cnn_test_accuracy,
              static_cast<long long>(result.cnn_parameters));
  std::printf("mlp test accuracy %.4f (%lld parameters)\n", result.mlp_test_accuracy,
              static_cast<long long>(result.mlp_parameters));
  return 0;
}

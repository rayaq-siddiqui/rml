#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "examples/vit/vit.h"

int main(int argc, char** argv) {
  rml::examples::VitOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.epochs = std::strtoll(argv[2], nullptr, 10);
  if (argc > 3) options.train_size = std::strtoll(argv[3], nullptr, 10);
  const rml::examples::VitResult result = rml::examples::TrainVit(options);
  for (std::size_t epoch = 0; epoch < result.epoch_loss.size(); ++epoch) {
    std::printf("epoch %zu  loss %.4f\n", epoch + 1, result.epoch_loss[epoch]);
  }
  std::printf("train accuracy %.4f, test accuracy %.4f (%lld parameters)\n", result.train_accuracy,
              result.test_accuracy, static_cast<long long>(result.parameters));
  return 0;
}

#include <cstdio>
#include <cstdlib>

#include "examples/multimodal/multimodal.h"

int main(int argc, char** argv) {
  rml::examples::MultimodalOptions options;
  if (argc > 1) {
    options.data.seed = std::strtoull(argv[1], nullptr, 10);
    options.model.seed = options.data.seed;
  }
  if (argc > 2) options.model.epochs = std::strtoll(argv[2], nullptr, 10);
  if (argc > 3) options.model.temperature = std::strtof(argv[3], nullptr);
  if (argc > 4) options.data.train_size = std::strtoll(argv[4], nullptr, 10);
  const rml::examples::MultimodalResult result = rml::examples::CompareModels(options);
  std::printf("CLIP loss: epoch 1 %.3f, epoch %zu %.3f\n\n", result.clip_epoch_loss.front(),
              result.clip_epoch_loss.size(), result.clip_epoch_loss.back());
  std::printf("%-26s %10s %10s\n", "accuracy over 32 labels", "seen", "held out");
  std::printf("%-26s %9.1f%% %9.1f%%\n", "CLIP, nearest caption", 100 * result.clip.seen,
              100 * result.clip.held_out);
  std::printf("%-26s %9.1f%% %9.1f%%\n", "classifier, 24 outputs", 100 * result.classifier.seen,
              100 * result.classifier.held_out);
  std::printf("%-26s %9.1f%% %9.1f%%\n", "chance", 100.0 / rml::examples::kConcepts,
              100.0 / rml::examples::kConcepts);
  std::printf(
      "\nCLIP on held-out images, words right: shape %.1f%%, size %.1f%%, position %.1f%%\n",
      100 * result.held_out_shape, 100 * result.held_out_size, 100 * result.held_out_position);
  return 0;
}

// Trains the diffusion model on eight Gaussians on a ring and prints where
// its samples land.
//   bazel run --config=opt //examples/diffusion -- [seed] [epochs] [hidden] [lr]

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "examples/diffusion/diffusion.h"

int main(int argc, char** argv) {
  rml::examples::DiffusionOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.epochs = std::strtoll(argv[2], nullptr, 10);
  if (argc > 3) options.hidden_size = std::strtoll(argv[3], nullptr, 10);
  if (argc > 4) options.lr = std::strtof(argv[4], nullptr);
  const rml::examples::DiffusionResult result = rml::examples::TrainDiffusion(options);
  for (std::size_t epoch = 0; epoch < result.epoch_loss.size(); epoch += 5) {
    std::printf("epoch %3zu  noise mse %.4f\n", epoch + 1, result.epoch_loss[epoch]);
  }
  std::printf("samples within 3 sd of a mode: %.1f%% (N(0, I) noise: %.1f%%)\n",
              100.0 * result.near_mode_fraction, 100.0 * result.baseline_near_mode_fraction);
  std::printf("share per mode:");
  for (const float share : result.mode_share) std::printf(" %.3f", share);
  std::printf("\n\n");

  // A 2-D histogram of the samples over [-3, 3]^2.
  constexpr int kCells = 33;
  std::vector<std::string> canvas(kCells, std::string(kCells, '.'));
  const float* points = result.samples.data<float>();
  for (std::int64_t i = 0; i < result.samples.shape()[0]; ++i) {
    const int col = static_cast<int>((points[2 * i] + 3.0f) / 6.0f * kCells);
    const int row = static_cast<int>((3.0f - points[2 * i + 1]) / 6.0f * kCells);
    if (row < 0 || row >= kCells || col < 0 || col >= kCells) continue;
    char& cell = canvas[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)];
    cell = cell == '.' ? '+' : '#';
  }
  for (const std::string& line : canvas) std::printf("%s\n", line.c_str());
  return 0;
}

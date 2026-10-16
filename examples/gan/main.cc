// Trains a GAN on eight Gaussians on a ring and prints where its samples
// land.
//   bazel run --config=opt //examples/gan -- [seed] [steps] [batch]

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "examples/gan/gan.h"

int main(int argc, char** argv) {
  rml::examples::GanOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.steps = std::strtoll(argv[2], nullptr, 10);
  if (argc > 3) options.batch_size = std::strtoll(argv[3], nullptr, 10);
  const rml::examples::GanResult result = rml::examples::TrainGan(options);
  for (std::size_t i = 0; i < result.discriminator_loss.size(); i += 5) {
    std::printf("steps %5zu  D loss %.3f  G loss %.3f\n", 100 * (i + 1),
                result.discriminator_loss[i], result.generator_loss[i]);
  }
  for (const rml::examples::GanSnapshot& snapshot : result.snapshots) {
    std::printf("after %5lld steps: %5.1f%% near a mode, largest mode share %.3f\n",
                static_cast<long long>(snapshot.step), 100.0 * snapshot.near_mode_fraction,
                snapshot.largest_mode_share);
  }
  std::printf("samples within 3 sd of a mode: %.1f%%, modes covered: %lld of 8\n",
              100.0 * result.near_mode_fraction, static_cast<long long>(result.modes_covered));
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

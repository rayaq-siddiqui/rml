// Trains flow matching on eight Gaussians on a ring and prints where its
// samples land for a few Euler step counts.
//   bazel run --config=opt //examples/flow_matching -- [seed] [epochs]

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "examples/flow_matching/flow_matching.h"

int main(int argc, char** argv) {
  rml::examples::FlowMatchingOptions options;
  options.sample_steps = {1, 2, 4, 8, 16, 32, 100};
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.epochs = std::strtoll(argv[2], nullptr, 10);
  const rml::examples::FlowMatchingResult result = rml::examples::TrainFlowMatching(options);
  for (std::size_t epoch = 0; epoch < result.epoch_loss.size(); epoch += 5) {
    std::printf("epoch %3zu  velocity mse %.4f\n", epoch + 1, result.epoch_loss[epoch]);
  }
  for (std::size_t i = 0; i < options.sample_steps.size(); ++i) {
    std::printf("%3lld Euler steps: %5.1f%% of samples within 3 sd of a mode\n",
                static_cast<long long>(options.sample_steps[i]),
                100.0 * result.near_mode_fraction[i]);
  }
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

// Trains a diffusion model with a U-Net noise predictor on 12 x 12 glyph
// images, and the same network without its skips, and prints samples.
//   bazel run --config=opt //examples/diffusion_unet -- [seed] [epochs] [channels]
//       [batch] [lr] [samples]

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "examples/diffusion_unet/diffusion_unet.h"
#include "rml/core/tensor.h"

namespace {

void Report(const char* name, const rml::examples::DiffusionUnetModelResult& result) {
  std::printf(
      "%-9s %6lld params  final loss %.4f  held-out mse t<25 %.4f t>=25 %.4f  "
      "clean glyphs %.1f%% (%lld of 6 kinds)\n",
      name, static_cast<long long>(result.parameters), result.epoch_loss.back(),
      result.low_noise_mse, result.high_noise_mse, 100.0 * result.clean_fraction,
      static_cast<long long>(result.glyphs_seen));
}

void PrintSamples(const rml::Tensor& samples, std::int64_t count) {
  const std::int64_t size = rml::examples::kUnetImageSize;
  for (std::int64_t row = 0; row < size; ++row) {
    for (std::int64_t i = 0; i < count; ++i) {
      for (std::int64_t col = 0; col < size; ++col) {
        std::putchar(samples.data<float>()[(i * size + row) * size + col] > 0 ? '#' : '.');
      }
      std::printf("  ");
    }
    std::printf("\n");
  }
}

}  // namespace

int main(int argc, char** argv) {
  rml::examples::DiffusionUnetOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.epochs = std::strtoll(argv[2], nullptr, 10);
  if (argc > 3) options.unet.channels = std::strtoll(argv[3], nullptr, 10);
  if (argc > 4) options.batch_size = std::strtoll(argv[4], nullptr, 10);
  if (argc > 5) options.lr = std::strtof(argv[5], nullptr);
  if (argc > 6) options.num_samples = std::strtoll(argv[6], nullptr, 10);
  const rml::examples::DiffusionUnetResult result = rml::examples::CompareSkips(options);
  Report("u-net", result.unet);
  Report("no skips", result.no_skips);
  std::printf("\nu-net samples:\n");
  PrintSamples(result.unet.samples, 8);
  std::printf("\nno-skip samples:\n");
  PrintSamples(result.no_skips.samples, 8);
  return 0;
}

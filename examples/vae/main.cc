// Trains the VAE on bars images, then prints decodes across its latent space.
//   bazel run --config=opt //examples/vae -- [seed] [epochs]

#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "examples/vae/vae.h"

int main(int argc, char** argv) {
  rml::examples::VaeOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.epochs = std::strtoll(argv[2], nullptr, 10);
  const rml::examples::VaeResult result = rml::examples::TrainVae(options);
  for (std::size_t epoch = 0; epoch < result.epoch_loss.size(); ++epoch) {
    std::printf("epoch %2zu  -elbo %7.3f  kl %.3f\n", epoch + 1, result.epoch_loss[epoch],
                result.epoch_kl[epoch]);
  }
  std::printf("test reconstruction pixel accuracy %.4f\n", result.reconstruction_accuracy);
  std::printf("prior samples: %.1f%% valid, reaching %lld of 64 images\n",
              100.0 * result.valid_sample_fraction,
              static_cast<long long>(result.distinct_samples));

  // The 5x5 latent grid over [-2, 2]^2: z_1 down, z_2 across.
  constexpr int kGrid = 5;
  constexpr int kSide = static_cast<int>(rml::examples::kBarsSide);
  if (result.latent_grid.empty()) return 0;
  std::printf("\ndecodes of a latent grid over [-2, 2]^2\n");
  for (int gi = 0; gi < kGrid; ++gi) {
    for (int row = 0; row < kSide; ++row) {
      for (int gj = 0; gj < kGrid; ++gj) {
        const float* image = result.latent_grid.data() + (gi * kGrid + gj) * kSide * kSide;
        for (int col = 0; col < kSide; ++col)
          std::putchar(image[row * kSide + col] > 0 ? '#' : '.');
        std::printf("  ");
      }
      std::putchar('\n');
    }
    std::putchar('\n');
  }
  return 0;
}

#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "examples/encoder/encoder.h"

int main(int argc, char** argv) {
  rml::examples::PretrainOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.epochs = std::strtoll(argv[2], nullptr, 10);
  const rml::examples::EncoderResult result = rml::examples::CompareEncoderAndCausal(options);
  std::printf("%lld parameters in each model\n", static_cast<long long>(result.parameters));
  for (std::size_t epoch = 0; epoch < result.encoder_loss.size(); ++epoch) {
    std::printf("epoch %zu  masked-token loss: encoder %.4f  causal %.4f\n", epoch + 1,
                result.encoder_loss[epoch], result.causal_loss[epoch]);
  }
  std::printf("masked-token accuracy     first half  second half\n");
  std::printf("  encoder (bidirectional)   %5.1f%%      %5.1f%%\n", 100 * result.encoder.first_half,
              100 * result.encoder.second_half);
  std::printf("  causal mask               %5.1f%%      %5.1f%%\n", 100 * result.causal.first_half,
              100 * result.causal.second_half);
  std::printf("  (chance: %.1f%%)\n", 100.0 / rml::examples::kNumSymbols);
  return 0;
}

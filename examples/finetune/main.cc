#include <cstdio>
#include <cstdlib>

#include "examples/finetune/finetune.h"

int main(int argc, char** argv) {
  rml::examples::FinetuneOptions options;
  if (argc > 1) options.seed = options.pretrain.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.labelled_size = std::strtoll(argv[2], nullptr, 10);
  if (argc > 3) options.epochs = std::strtoll(argv[3], nullptr, 10);
  if (argc > 4) options.finetune_lr = std::strtof(argv[4], nullptr);
  const rml::examples::FinetuneResult result = rml::examples::CompareFinetuning(options);
  std::printf("%lld labelled sequences; encoder %lld parameters, head %lld\n",
              static_cast<long long>(options.labelled_size),
              static_cast<long long>(result.encoder_parameters),
              static_cast<long long>(result.head_parameters));
  std::printf("palindrome-or-not test accuracy\n");
  std::printf("  from scratch   %5.1f%%\n", 100 * result.scratch_accuracy);
  std::printf("  linear probe   %5.1f%%\n", 100 * result.probe_accuracy);
  std::printf("  fine-tuned     %5.1f%%\n", 100 * result.finetune_accuracy);
  return 0;
}

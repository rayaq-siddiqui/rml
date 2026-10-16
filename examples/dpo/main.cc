#include <cstdio>
#include <cstdlib>

#include "examples/dpo/dpo.h"

int main(int argc, char** argv) {
  rml::examples::DpoOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.num_pairs = std::strtoll(argv[2], nullptr, 10);
  if (argc > 3) options.dpo_epochs = std::strtoll(argv[3], nullptr, 10);
  if (argc > 4) options.dpo_lr = std::strtof(argv[4], nullptr);
  const rml::examples::DpoResult result = rml::examples::RunDpo(options);
  std::printf("%lld preference pairs; %lld parameters\n", static_cast<long long>(options.num_pairs),
              static_cast<long long>(result.parameters));
  std::printf("            digit sum   KL from reference   held-out pairs ordered\n");
  std::printf("  reference   %5.2f\n", result.reference_digit_sum);
  for (const rml::examples::PolicyStats& policy : result.policies) {
    std::printf("  beta %-5.2f  %5.2f        %6.3f              %5.1f%%\n", policy.beta,
                policy.mean_digit_sum, policy.kl_from_reference, 100 * policy.pair_accuracy);
  }
  return 0;
}

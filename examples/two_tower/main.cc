// Trains two-tower retrievers on synthetic clicks with and without the logQ
// correction and reports recall on warm and cold-start items.
//   bazel run --config=opt //examples/two_tower -- [seed] [epochs] [lr]

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "examples/two_tower/two_tower.h"

int main(int argc, char** argv) {
  rml::examples::TwoTowerOptions options;
  if (argc > 1) options.data.seed = options.tower.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.tower.epochs = std::strtoll(argv[2], nullptr, 10);
  if (argc > 3) options.tower.lr = std::strtof(argv[3], nullptr);
  const rml::examples::TwoTowerResult result = rml::examples::CompareRetrievers(options);
  std::printf("%lld training clicks, %.1f%% of them on the top 1%% of items\n\n",
              static_cast<long long>(result.train_clicks), 100.0 * result.top_percent_share);
  std::printf("%-22s %12s %12s\n", "", "warm R@10", "cold R@10");
  for (const auto& score : result.scores) {
    std::printf("%-22s %11.1f%% %11.1f%%\n", score.name.c_str(), 100.0 * score.recall.warm,
                100.0 * score.recall.cold);
  }
  std::printf(
      "\nIVF (%lld lists, %lld probes): %.1f%% of the exact top %lld, scoring %.1f%% of items\n",
      static_cast<long long>(options.ivf_lists), static_cast<long long>(options.ivf_probes),
      100.0 * result.ivf_recall, static_cast<long long>(options.k),
      100.0 * result.ivf_scanned_fraction);
  return 0;
}

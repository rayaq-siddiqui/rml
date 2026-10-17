#include <cstdio>
#include <cstdlib>
#include <vector>

#include "examples/online_learning/online_learning.h"

int main(int argc, char** argv) {
  rml::examples::OnlineLearningOptions options;
  if (argc > 1) options.stream.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.learner.constant_lr = std::strtod(argv[2], nullptr);
  if (argc > 3) options.learner.ftrl_l1 = std::strtod(argv[3], nullptr);
  const std::vector<rml::examples::LearnerScore> scores = rml::examples::CompareLearners(options);
  std::printf("Prequential log loss (accuracy); %lld features, %lld informative, drift at %lld\n\n",
              static_cast<long long>(options.stream.features),
              static_cast<long long>(options.stream.informative),
              static_cast<long long>(options.stream.drift_step));
  std::printf("%-18s %16s %16s %16s %9s\n", "learner", "before drift", "after drift", "last steps",
              "nonzeros");
  for (const auto& score : scores) {
    std::printf("%-18s %7.3f (%5.1f%%) %7.3f (%5.1f%%) %7.3f (%5.1f%%) %9lld\n", score.name.c_str(),
                score.before_drift.log_loss, 100 * score.before_drift.accuracy,
                score.after_drift.log_loss, 100 * score.after_drift.accuracy, score.final.log_loss,
                100 * score.final.accuracy, static_cast<long long>(score.nonzero_weights));
  }
  return 0;
}

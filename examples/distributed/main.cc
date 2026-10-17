#include <cstdio>
#include <cstdlib>

#include "examples/distributed/distributed.h"

namespace {

using rml::examples::TrainOptions;

void Report(const char* label, const rml::examples::Problem& problem, const TrainOptions& options) {
  const rml::examples::TrainResult r = rml::examples::Train(problem, options);
  std::printf("  %-22s %6lld steps  test acc %5.1f%%  loss %.3f  sent/step %6.0f\n", label,
              static_cast<long long>(r.steps), 100 * r.test_accuracy, r.test_loss,
              static_cast<double>(r.values_sent_per_worker) / static_cast<double>(r.steps));
}

}  // namespace

int main(int argc, char** argv) {
  TrainOptions base;
  if (argc > 1) base.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) base.epochs = std::atoi(argv[2]);
  const rml::examples::Problem problem = rml::examples::MakeProblem(32768, 8192, base.seed);
  std::printf("%lld parameters, %lld training examples\n",
              static_cast<long long>(rml::examples::ParameterCount(problem.shape)),
              static_cast<long long>(problem.train.size()));

  std::printf("global batch 256 split over K workers:\n");
  for (const int k : {1, 2, 4, 8}) {
    TrainOptions o = base;
    o.workers = k;
    o.per_worker_batch = 256 / k;
    char label[32];
    std::snprintf(label, sizeof(label), "K = %d", k);
    Report(label, problem, o);
  }

  std::printf("32 examples per worker, lr 0.02 (K = 1) or 0.02 K with a one-epoch warmup:\n");
  for (const int k : {1, 4, 16, 64}) {
    for (const bool scaled : {false, true}) {
      if (k == 1 && scaled) continue;
      TrainOptions o = base;
      o.workers = k;
      o.lr = 0.02f * (scaled ? static_cast<float>(k) : 1.0f);
      o.warmup_steps = scaled ? problem.train.size() / (32 * k) : 0;
      char label[32];
      std::snprintf(label, sizeof(label), "K = %d%s", k, scaled ? ", scaled lr" : "");
      Report(label, problem, o);
    }
  }

  std::printf("local SGD, 8 workers of 32, averaging parameters every H steps:\n");
  for (const int h : {1, 4, 16, 64}) {
    TrainOptions o = base;
    o.workers = 8;
    o.lr = 0.1f;
    o.sync_every = h;
    char label[32];
    std::snprintf(label, sizeof(label), "H = %d", h);
    Report(label, problem, o);
  }
  return 0;
}

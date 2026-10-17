#include <cstdio>
#include <cstdlib>

#include "examples/drift/drift.h"

int main(int argc, char** argv) {
  using rml::examples::DriftKind;
  rml::examples::StreamOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.covariate_rate = std::strtod(argv[2], nullptr);
  if (argc > 3) options.per_day = std::strtoll(argv[3], nullptr, 10);
  const struct {
    const char* name;
    DriftKind kind;
  } scenarios[] = {
      {"no drift", DriftKind::kNone},
      {"covariate drift from day 20", DriftKind::kCovariate},
      {"concept drift on day 30", DriftKind::kConcept},
  };
  for (const auto& scenario : scenarios) {
    const rml::examples::ScenarioReport report =
        rml::examples::MonitorStream(options, scenario.kind);
    std::printf("%s (reference accuracy %.1f%%, last day %.1f%%)\n", scenario.name,
                100 * report.reference_accuracy, 100 * report.daily_accuracy.back());
    for (const auto& d : report.detectors) {
      if (d.first_alarm < 0) {
        std::printf("  %-30s never alarms\n", d.name.c_str());
      } else {
        std::printf("  %-30s first alarm day %2d, %2d of %d days in alarm\n", d.name.c_str(),
                    d.first_alarm, d.alarms, options.days);
      }
    }
  }
  return 0;
}

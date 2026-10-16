#include <cstdio>
#include <cstdlib>

#include "examples/time_series/time_series.h"

int main(int argc, char** argv) {
  rml::examples::TimeSeriesOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.lags = std::strtoll(argv[2], nullptr, 10);
  if (argc > 3) options.series.noise_ar = std::strtod(argv[3], nullptr);
  const rml::examples::TimeSeriesResult result = rml::examples::CompareForecasters(options);
  std::printf("%lld test origins, horizon %lld; Holt-Winters alpha %.2f beta %.2f gamma %.2f\n",
              static_cast<long long>(result.num_origins),
              static_cast<long long>(rml::examples::kPeriod), result.holt_winters.alpha,
              result.holt_winters.beta, result.holt_winters.gamma);
  std::printf("%-24s %9s %9s %9s %7s\n", "method", "mae h=1", "mae h=24", "mae", "mase");
  for (const auto& method : result.methods) {
    std::printf("%-24s %9.3f %9.3f %9.3f %7.3f\n", method.name.c_str(),
                method.errors.mae_by_horizon.front(), method.errors.mae_by_horizon.back(),
                method.errors.mae, method.errors.mase);
  }
  return 0;
}

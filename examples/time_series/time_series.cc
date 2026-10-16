#include "examples/time_series/time_series.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <vector>

#include "rml/classical/linear_regression.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

std::size_t Index(std::int64_t i) { return static_cast<std::size_t>(i); }

std::int64_t Size(std::span<const double> values) {
  return static_cast<std::int64_t>(values.size());
}

}  // namespace

std::vector<double> MakeSeasonalSeries(const SeriesOptions& options, std::uint64_t seed) {
  RML_CHECK(options.length > 0, "length must be positive");
  random::Generator gen(seed, /*stream=*/32);
  std::vector<double> series(Index(options.length));
  // Start the noise from its stationary distribution.
  double noise = options.noise_sd / std::sqrt(1 - options.noise_ar * options.noise_ar) *
                 static_cast<double>(gen.NextNormal());
  for (std::int64_t t = 0; t < options.length; ++t) {
    if (t > 0) {
      noise = options.noise_ar * noise + options.noise_sd * static_cast<double>(gen.NextNormal());
    }
    const auto time = static_cast<double>(t);
    series[Index(t)] =
        options.level + options.slope * time +
        options.amplitude * std::sin(2 * std::numbers::pi * time / static_cast<double>(kPeriod)) +
        noise;
  }
  return series;
}

std::vector<double> NaiveForecast(std::span<const double> history, std::int64_t horizon) {
  RML_CHECK(!history.empty(), "history must not be empty");
  return std::vector<double>(Index(horizon), history.back());
}

std::vector<double> SeasonalNaiveForecast(std::span<const double> history, std::int64_t horizon,
                                          std::int64_t period) {
  const std::int64_t n = Size(history);
  RML_CHECK(period > 0 && n >= period, "history must cover a period");
  std::vector<double> forecast(Index(horizon));
  for (std::int64_t h = 0; h < horizon; ++h) {
    forecast[Index(h)] = history[Index(n - period + h % period)];
  }
  return forecast;
}

std::vector<double> HoltWintersForecast(std::span<const double> history, std::int64_t horizon,
                                        std::int64_t period, const HoltWintersParams& params) {
  const std::int64_t n = Size(history);
  RML_CHECK(period > 0 && n >= 2 * period, "history must cover two periods");
  const auto m = static_cast<double>(period);
  double first_mean = 0;
  double second_mean = 0;
  for (std::int64_t i = 0; i < period; ++i) {
    first_mean += history[Index(i)] / m;
    second_mean += history[Index(period + i)] / m;
  }
  // The first period's mean is the line's value at its midpoint, (m - 1) / 2.
  double trend = (second_mean - first_mean) / m;
  double level = first_mean + trend * (m - 1) / 2;
  std::vector<double> season(Index(period));
  for (std::int64_t i = 0; i < period; ++i) {
    season[Index(i)] =
        history[Index(i)] - (first_mean + trend * (static_cast<double>(i) - (m - 1) / 2));
  }
  for (std::int64_t t = period; t < n; ++t) {
    double& offset = season[Index(t % period)];
    const double y = history[Index(t)];
    const double previous_level = level;
    level = params.alpha * (y - offset) + (1 - params.alpha) * (level + trend);
    trend = params.beta * (level - previous_level) + (1 - params.beta) * trend;
    offset = params.gamma * (y - level) + (1 - params.gamma) * offset;
  }
  std::vector<double> forecast(Index(horizon));
  for (std::int64_t h = 1; h <= horizon; ++h) {
    forecast[Index(h - 1)] =
        level + static_cast<double>(h) * trend + season[Index((n - 1 + h) % period)];
  }
  return forecast;
}

SeasonalAutoregression::SeasonalAutoregression(std::int64_t lags, std::int64_t period)
    : lags_(lags), period_(period) {
  RML_CHECK(lags > 0 && period >= 0, "lags must be positive and period non-negative");
}

std::vector<double> SeasonalAutoregression::Difference(std::span<const double> history) const {
  std::vector<double> w;
  for (std::int64_t t = period_; t < Size(history); ++t) {
    w.push_back(history[Index(t)] - (period_ > 0 ? history[Index(t - period_)] : 0.0));
  }
  return w;
}

Status SeasonalAutoregression::Fit(std::span<const double> history) {
  const std::vector<double> w = Difference(history);
  const std::int64_t rows = static_cast<std::int64_t>(w.size()) - lags_;
  if (rows <= lags_) return InvalidArgumentError("history is too short for the lags");
  Tensor x = Tensor::Empty(Shape{rows, lags_}, DType::kF32);
  Tensor y = Tensor::Empty(Shape{rows}, DType::kF32);
  for (std::int64_t r = 0; r < rows; ++r) {
    const std::int64_t t = lags_ + r;
    for (std::int64_t k = 1; k <= lags_; ++k) {
      x.data<float>()[r * lags_ + k - 1] = static_cast<float>(w[Index(t - k)]);
    }
    y.data<float>()[r] = static_cast<float>(w[Index(t)]);
  }
  classical::LinearRegression regression;
  if (Status status = regression.Fit(x, y); !status.ok()) return status;
  coef_ = regression.coef();
  intercept_ = regression.intercept();
  return OkStatus();
}

std::vector<double> SeasonalAutoregression::Forecast(std::span<const double> history,
                                                     std::int64_t horizon) const {
  RML_CHECK(coef_.numel() == lags_, "Fit must succeed before Forecast");
  std::vector<double> w = Difference(history);
  RML_CHECK(static_cast<std::int64_t>(w.size()) >= lags_, "history is too short for the lags");
  std::vector<double> y(history.begin(), history.end());
  const std::int64_t n = Size(history);
  for (std::int64_t h = 0; h < horizon; ++h) {
    double next = intercept_;
    const auto end = static_cast<std::int64_t>(w.size());
    for (std::int64_t k = 1; k <= lags_; ++k) {
      next += static_cast<double>(coef_.data<float>()[k - 1]) * w[Index(end - k)];
    }
    w.push_back(next);
    y.push_back(next + (period_ > 0 ? y[Index(n + h - period_)] : 0.0));
  }
  return {y.begin() + n, y.end()};
}

double SeasonalNaiveScale(std::span<const double> history, std::int64_t period) {
  RML_CHECK(Size(history) > period, "history must be longer than a period");
  double total = 0;
  for (std::int64_t t = period; t < Size(history); ++t) {
    total += std::abs(history[Index(t)] - history[Index(t - period)]);
  }
  return total / static_cast<double>(Size(history) - period);
}

TimeSeriesResult CompareForecasters(const TimeSeriesOptions& options) {
  const std::vector<double> series = MakeSeasonalSeries(options.series, options.seed);
  const std::int64_t test_start = options.series.length - options.test_size;
  const std::int64_t validation_start = test_start - options.validation_size;
  RML_CHECK(validation_start >= 4 * kPeriod, "the series is too short for the windows");
  const std::span<const double> before_test = std::span(series).first(Index(test_start));
  const double scale = SeasonalNaiveScale(before_test, kPeriod);

  TimeSeriesResult result;
  double best_validation = 0;
  for (const double alpha : {0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9}) {
    for (const double beta : {0.0, 0.01, 0.05, 0.1}) {
      for (const double gamma : {0.01, 0.02, 0.05, 0.1, 0.2, 0.5}) {
        const HoltWintersParams params{.alpha = alpha, .beta = beta, .gamma = gamma};
        const double mae = Backtest(
                               before_test,
                               [&](std::span<const double> history, std::int64_t horizon) {
                                 return HoltWintersForecast(history, horizon, kPeriod, params);
                               },
                               validation_start, kPeriod, kPeriod, scale)
                               .mae;
        if (best_validation == 0 || mae < best_validation) {
          best_validation = mae;
          result.holt_winters = params;
        }
      }
    }
  }

  SeasonalAutoregression autoregression(options.lags, kPeriod);
  RML_CHECK(autoregression.Fit(before_test).ok(), "the autoregression could not be fitted");

  const auto backtest = [&](const auto& forecaster) {
    return Backtest(std::span<const double>(series), forecaster, test_start, kPeriod, kPeriod,
                    scale);
  };
  result.methods.push_back({"naive", backtest(NaiveForecast)});
  result.methods.push_back(
      {"seasonal naive", backtest([](std::span<const double> history, std::int64_t horizon) {
         return SeasonalNaiveForecast(history, horizon, kPeriod);
       })});
  result.methods.push_back(
      {"Holt-Winters", backtest([&](std::span<const double> history, std::int64_t horizon) {
         return HoltWintersForecast(history, horizon, kPeriod, result.holt_winters);
       })});
  result.methods.push_back({"seasonal autoregression",
                            backtest([&](std::span<const double> history, std::int64_t horizon) {
                              return autoregression.Forecast(history, horizon);
                            })});
  result.num_origins = options.test_size / kPeriod;
  return result;
}

}  // namespace rml::examples

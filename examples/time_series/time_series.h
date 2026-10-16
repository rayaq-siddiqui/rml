#ifndef EXAMPLES_TIME_SERIES_TIME_SERIES_H_
#define EXAMPLES_TIME_SERIES_TIME_SERIES_H_

// Forecasting a trending, seasonal series, scored by a rolling-origin
// backtest.
// https://rayaq.ca/ml-models/time-series
//
// The series is an hourly-style signal: a linear trend, a daily cycle of
// kPeriod steps and AR(1) noise. Four forecasters predict the next kPeriod
// steps from everything observed so far:
//   - naive: the last value, the baseline for a random walk;
//   - seasonal naive: the value one period earlier;
//   - Holt-Winters: exponential smoothing of a level, a trend and kPeriod
//     seasonal offsets, with the smoothing rates picked on a validation
//     window;
//   - seasonal autoregression: linear regression of the seasonal difference
//     y_t - y_{t-kPeriod} on its own recent lags, forecast step by step by
//     feeding predictions back in, then undifferenced.
// Differencing turns the trend into a constant and removes the cycle, so
// the regression only has to model the noise; that is the "I" in ARIMA. But
// it also differences the noise, e_t - e_{t-kPeriod}, so each forecast leans
// on one noisy value from a period ago.
//
// Time order is never shuffled: every choice (the smoothing rates, the
// regression weights) is made on data before the test window, and each
// forecast sees only the observations before its origin. The forecasts are
// scored at origins one period apart through the test window; MASE divides
// the mean absolute error by the in-sample error of the seasonal naive
// forecast, so below 1 beats it. Over seeds 0 to 2 the autoregression is
// best one step ahead, at about half the seasonal naive error, because the
// noise persists; Holt-Winters is best overall (MASE 0.61 to 0.71 against
// 0.67 to 0.78) and a period ahead, where that memory has decayed: the
// validation window picks small smoothing rates, so it averages the cycle
// over many periods instead of copying one.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::examples {

inline constexpr std::int64_t kPeriod = 24;

struct SeriesOptions {
  std::int64_t length = 2400;
  double level = 10;
  double slope = 0.02;
  double amplitude = 3;
  // e_t = noise_ar * e_{t-1} + noise_sd * z_t.
  double noise_ar = 0.7;
  double noise_sd = 0.5;
};

// level + slope t + amplitude sin(2 pi t / kPeriod) + e_t.
std::vector<double> MakeSeasonalSeries(const SeriesOptions& options, std::uint64_t seed);

std::vector<double> NaiveForecast(std::span<const double> history, std::int64_t horizon);
std::vector<double> SeasonalNaiveForecast(std::span<const double> history, std::int64_t horizon,
                                          std::int64_t period);

struct HoltWintersParams {
  double alpha = 0.5;  // level
  double beta = 0.1;   // trend
  double gamma = 0.1;  // seasonal offsets
};

// Additive Holt-Winters. The level, trend and offsets start from the first
// two periods, exactly for a noise-free line plus a periodic signal, and are
// then updated through the rest of the history. Needs two periods.
std::vector<double> HoltWintersForecast(std::span<const double> history, std::int64_t horizon,
                                        std::int64_t period, const HoltWintersParams& params);

// w_t = y_t - y_{t-period} (w_t = y_t when period is 0) is modelled as
// w_t = intercept + sum over k of coef[k-1] w_{t-k}, k = 1..lags.
class SeasonalAutoregression {
 public:
  SeasonalAutoregression(std::int64_t lags, std::int64_t period);

  // Least squares on every complete window of the history.
  Status Fit(std::span<const double> history);
  // Forecasts recursively from the end of the history.
  std::vector<double> Forecast(std::span<const double> history, std::int64_t horizon) const;

  const Tensor& coef() const { return coef_; }  // f32 [lags]
  float intercept() const { return intercept_; }

 private:
  std::vector<double> Difference(std::span<const double> history) const;

  std::int64_t lags_;
  std::int64_t period_;
  Tensor coef_;
  float intercept_ = 0;
};

struct BacktestErrors {
  std::vector<double> mae_by_horizon;
  double mae = 0;
  double mase = 0;
};

// Forecasts `horizon` steps from origins first_origin, first_origin + step,
// ... while the whole horizon fits in the series, and averages the absolute
// errors. mase divides mae by `scale`.
template <typename Forecaster>
BacktestErrors Backtest(std::span<const double> series, const Forecaster& forecaster,
                        std::int64_t first_origin, std::int64_t horizon, std::int64_t step,
                        double scale);

// Mean |y_t - y_{t-period}| over the history: the MASE denominator.
double SeasonalNaiveScale(std::span<const double> history, std::int64_t period);

struct TimeSeriesOptions {
  SeriesOptions series;
  std::int64_t validation_size = 480;
  std::int64_t test_size = 480;
  std::int64_t lags = 2 * kPeriod;
  std::uint64_t seed = 0;
};

struct MethodErrors {
  std::string name;
  BacktestErrors errors;
};

struct TimeSeriesResult {
  std::vector<MethodErrors> methods;
  HoltWintersParams holt_winters;
  std::int64_t num_origins = 0;
};

TimeSeriesResult CompareForecasters(const TimeSeriesOptions& options);

template <typename Forecaster>
BacktestErrors Backtest(std::span<const double> series, const Forecaster& forecaster,
                        std::int64_t first_origin, std::int64_t horizon, std::int64_t step,
                        double scale) {
  BacktestErrors errors;
  errors.mae_by_horizon.assign(static_cast<std::size_t>(horizon), 0.0);
  std::int64_t origins = 0;
  for (std::int64_t origin = first_origin;
       origin + horizon <= static_cast<std::int64_t>(series.size()); origin += step) {
    const std::vector<double> forecast =
        forecaster(series.first(static_cast<std::size_t>(origin)), horizon);
    for (std::int64_t h = 0; h < horizon; ++h) {
      const double error =
          forecast[static_cast<std::size_t>(h)] - series[static_cast<std::size_t>(origin + h)];
      errors.mae_by_horizon[static_cast<std::size_t>(h)] += error < 0 ? -error : error;
    }
    ++origins;
  }
  for (double& mae : errors.mae_by_horizon) {
    mae /= static_cast<double>(origins);
    errors.mae += mae / static_cast<double>(horizon);
  }
  errors.mase = errors.mae / scale;
  return errors;
}

}  // namespace rml::examples

#endif  // EXAMPLES_TIME_SERIES_TIME_SERIES_H_

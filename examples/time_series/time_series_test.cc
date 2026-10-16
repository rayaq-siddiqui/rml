#include "examples/time_series/time_series.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/tensor.h"

namespace rml::examples {
namespace {

SeriesOptions NoiseFree() { return {.length = 10 * kPeriod, .noise_ar = 0, .noise_sd = 0}; }

TEST(SeasonalSeriesTest, IsTrendPlusCyclePlusPersistentNoise) {
  const SeriesOptions options;
  const std::vector<double> clean = MakeSeasonalSeries(NoiseFree(), 0);
  EXPECT_NEAR(clean[6], 10 + 0.02 * 6 + 3, 1e-12);
  const std::vector<double> series = MakeSeasonalSeries(options, 1);
  ASSERT_EQ(static_cast<std::int64_t>(series.size()), options.length);
  const std::vector<double> signal =
      MakeSeasonalSeries({.length = options.length, .noise_sd = 0}, 1);
  std::vector<double> noise(series.size());
  for (std::size_t t = 0; t < series.size(); ++t) noise[t] = series[t] - signal[t];
  double variance = 0;
  double lag_one = 0;
  for (std::size_t t = 1; t < noise.size(); ++t) {
    variance += noise[t] * noise[t];
    lag_one += noise[t] * noise[t - 1];
  }
  // AR(1) noise: lag-one autocorrelation 0.7 and variance 0.25 / (1 - 0.49).
  EXPECT_NEAR(lag_one / variance, 0.7, 0.05);
  EXPECT_NEAR(variance / static_cast<double>(noise.size() - 1), 0.25 / 0.51, 0.08);
}

TEST(BaselinesTest, RepeatTheLastValueOrTheLastPeriod) {
  const std::vector<double> history = {1, 2, 3, 4, 5};
  EXPECT_EQ(NaiveForecast(history, 3), (std::vector<double>{5, 5, 5}));
  EXPECT_EQ(SeasonalNaiveForecast(history, 5, 2), (std::vector<double>{4, 5, 4, 5, 4}));
}

// On a noise-free line plus a cycle the initial state is exact and every
// update leaves it unchanged, for any smoothing rates.
TEST(HoltWintersTest, ForecastsATrendingCycleExactly) {
  const std::vector<double> series = MakeSeasonalSeries(NoiseFree(), 0);
  const std::span<const double> history = std::span(series).first(8 * kPeriod);
  const std::vector<double> forecast =
      HoltWintersForecast(history, 2 * kPeriod, kPeriod, {.alpha = 0.3, .beta = 0.2, .gamma = 0.4});
  for (std::int64_t h = 0; h < 2 * kPeriod; ++h) {
    EXPECT_NEAR(forecast[static_cast<std::size_t>(h)],
                series[static_cast<std::size_t>(8 * kPeriod + h)], 1e-9);
  }
}

TEST(SeasonalAutoregressionTest, RecoversAnAr2Process) {
  std::vector<double> series = {0, 0};
  const std::vector<double> noise = MakeSeasonalSeries(
      {.length = 6000, .level = 0, .slope = 0, .amplitude = 0, .noise_ar = 0, .noise_sd = 1}, 3);
  for (std::size_t t = 2; t < noise.size(); ++t) {
    series.push_back(1 + 0.5 * series[t - 1] - 0.3 * series[t - 2] + noise[t]);
  }
  SeasonalAutoregression model(2, /*period=*/0);
  ASSERT_TRUE(model.Fit(series).ok());
  EXPECT_NEAR(model.coef().data<float>()[0], 0.5, 0.03);
  EXPECT_NEAR(model.coef().data<float>()[1], -0.3, 0.03);
  EXPECT_NEAR(model.intercept(), 1, 0.05);
}

// Past one period the forecast undifferences against its own earlier
// forecasts rather than observations.
TEST(SeasonalAutoregressionTest, UndifferencesTheRecursiveForecast) {
  const std::vector<double> series = MakeSeasonalSeries({.length = 20 * kPeriod}, 4);
  SeasonalAutoregression model(3, kPeriod);
  ASSERT_TRUE(model.Fit(series).ok());
  const std::vector<double> forecast = model.Forecast(series, 2 * kPeriod + 5);
  std::vector<double> y = series;
  std::vector<double> w;
  for (std::size_t t = kPeriod; t < y.size(); ++t) w.push_back(y[t] - y[t - kPeriod]);
  for (std::size_t h = 0; h < forecast.size(); ++h) {
    double next = model.intercept();
    for (std::size_t k = 1; k <= 3; ++k) {
      next += static_cast<double>(model.coef().data<float>()[k - 1]) * w[w.size() - k];
    }
    w.push_back(next);
    y.push_back(next + y[y.size() - kPeriod]);
    EXPECT_NEAR(forecast[h], y.back(), 1e-9);
  }
}

TEST(SeasonalAutoregressionTest, RejectsTooShortAHistory) {
  SeasonalAutoregression model(10, kPeriod);
  EXPECT_FALSE(model.Fit(std::vector<double>(kPeriod + 15, 1.0)).ok());
}

TEST(BacktestTest, AveragesAbsoluteErrorsByHorizon) {
  const std::vector<double> series = {0, 1, 2, 3, 4, 5, 6};
  // The naive forecast from origin o misses y_{o+h} by h + 1.
  const BacktestErrors errors = Backtest(series, NaiveForecast, 2, 2, 2, 4.0);
  EXPECT_EQ(errors.mae_by_horizon, (std::vector<double>{1, 2}));
  EXPECT_DOUBLE_EQ(errors.mae, 1.5);
  EXPECT_DOUBLE_EQ(errors.mase, 1.5 / 4);
  EXPECT_DOUBLE_EQ(SeasonalNaiveScale(series, 2), 2);
}

TEST(CompareForecastersTest, AutoregressionWinsShortHoltWintersLong) {
  const TimeSeriesResult result = CompareForecasters({});
  ASSERT_EQ(result.methods.size(), 4u);
  EXPECT_EQ(result.num_origins, 20);
  const BacktestErrors& naive = result.methods[0].errors;
  const BacktestErrors& seasonal = result.methods[1].errors;
  const BacktestErrors& holt_winters = result.methods[2].errors;
  const BacktestErrors& autoregression = result.methods[3].errors;
  // Seed 0: MASE 2.43, 0.97, 0.71 and 0.78; one step ahead the
  // autoregression's error is 0.48 to the seasonal naive's 0.78.
  EXPECT_GT(naive.mase, 1.5);
  EXPECT_LT(autoregression.mase, seasonal.mase);
  EXPECT_LT(holt_winters.mase, autoregression.mase);
  EXPECT_LT(autoregression.mae_by_horizon.front(), 0.7 * seasonal.mae_by_horizon.front());
  EXPECT_LT(autoregression.mae_by_horizon.front(), holt_winters.mae_by_horizon.front());
  EXPECT_LT(holt_winters.mae_by_horizon.back(), autoregression.mae_by_horizon.back());
}

}  // namespace
}  // namespace rml::examples

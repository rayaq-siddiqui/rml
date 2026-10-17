#include "examples/drift/drift.h"

#include <cmath>
#include <vector>

#include "gtest/gtest.h"

namespace rml::examples {
namespace {

std::vector<double> Ramp(int n, double offset) {
  std::vector<double> values;
  for (int i = 0; i < n; ++i) values.push_back(offset + i);
  return values;
}

TEST(PopulationStabilityIndexTest, ZeroOnIdenticalSamples) {
  EXPECT_NEAR(PopulationStabilityIndex(Ramp(1000, 0), Ramp(1000, 0)), 0, 1e-12);
}

TEST(PopulationStabilityIndexTest, GrowsWithTheShift) {
  const double small = PopulationStabilityIndex(Ramp(1000, 0), Ramp(1000, 50));
  const double large = PopulationStabilityIndex(Ramp(1000, 0), Ramp(1000, 300));
  EXPECT_GT(small, 0);
  EXPECT_GT(large, small);
}

TEST(PopulationStabilityIndexTest, AllMassInOneBin) {
  // Reference deciles hold 0.1 each; the current sample sits above every edge.
  const double psi = PopulationStabilityIndex(Ramp(1000, 0), std::vector<double>(10, 5000));
  const double expected = 9 * (1e-4 - 0.1) * std::log(1e-4 / 0.1) + 0.9 * std::log(10.0);
  EXPECT_NEAR(psi, expected, 1e-9);
}

TEST(KolmogorovSmirnovTest, KnownStatistics) {
  EXPECT_DOUBLE_EQ(KolmogorovSmirnov(Ramp(10, 0), Ramp(10, 0)), 0);
  EXPECT_DOUBLE_EQ(KolmogorovSmirnov(Ramp(10, 0), Ramp(10, 100)), 1);
  EXPECT_DOUBLE_EQ(KolmogorovSmirnov(Ramp(10, 0), Ramp(10, 5)), 0.5);
  EXPECT_DOUBLE_EQ(KolmogorovSmirnov({1, 2, 3, 4}, {2.5}), 0.5);
}

TEST(KolmogorovSmirnovTest, CriticalValue) {
  // The asymptotic 5% value is 1.358 * sqrt((n + m) / (n m)).
  EXPECT_NEAR(KolmogorovSmirnovCriticalValue(100, 100, 0.05), 1.358 * std::sqrt(0.02), 1e-3);
  EXPECT_LT(KolmogorovSmirnovCriticalValue(1000, 1000, 0.05),
            KolmogorovSmirnovCriticalValue(100, 100, 0.05));
}

TEST(MakeBatchTest, CovariateDriftShiftsOnlyFeatureZero) {
  const StreamOptions options;
  const Batch before = MakeBatch(options, DriftKind::kNone, 50, 2000);
  const Batch after = MakeBatch(options, DriftKind::kCovariate, 50, 2000);
  const double shift = options.covariate_rate * (50 - options.covariate_start + 1);
  EXPECT_NEAR(after.x[0][7] - before.x[0][7], shift, 1e-12);
  EXPECT_EQ(after.x[1], before.x[1]);
}

class MonitorStreamTest : public ::testing::Test {
 protected:
  static StreamOptions Options() {
    StreamOptions options;
    options.reference_size = 2000;
    options.per_day = 300;
    return options;
  }
};

TEST_F(MonitorStreamTest, NoDriftRarelyAlarms) {
  const ScenarioReport report = MonitorStream(Options(), DriftKind::kNone);
  ASSERT_EQ(report.detectors.size(), 4u);
  for (const DetectorReport& d : report.detectors) EXPECT_LE(d.alarms, 2) << d.name;
}

TEST_F(MonitorStreamTest, CovariateDriftTripsTheInputMonitors) {
  const StreamOptions options = Options();
  const ScenarioReport report = MonitorStream(options, DriftKind::kCovariate);
  for (int i = 0; i < 3; ++i) {
    EXPECT_GE(report.detectors[i].first_alarm, options.covariate_start) << report.detectors[i].name;
    EXPECT_GT(report.detectors[i].alarms, 20) << report.detectors[i].name;
  }
  EXPECT_EQ(report.detectors[3].alarms, 0);
}

TEST_F(MonitorStreamTest, ConceptDriftIsSeenOnlyByAccuracy) {
  const StreamOptions options = Options();
  const ScenarioReport report = MonitorStream(options, DriftKind::kConcept);
  for (int i = 0; i < 3; ++i) EXPECT_LE(report.detectors[i].alarms, 2) << report.detectors[i].name;
  EXPECT_GE(report.detectors[3].first_alarm, options.concept_day + options.label_delay);
  EXPECT_LE(report.detectors[3].first_alarm, options.concept_day + options.label_delay + 2);
  EXPECT_LT(report.daily_accuracy.back(), report.reference_accuracy - 0.1);
}

}  // namespace
}  // namespace rml::examples

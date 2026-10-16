#include "rml/optim/schedule.h"

#include "gtest/gtest.h"

namespace rml::optim {
namespace {

TEST(WarmupCosineTest, RampsUpThenAnneals) {
  EXPECT_FLOAT_EQ(WarmupCosine(0, 1, 10, 110), 0.1f);
  EXPECT_FLOAT_EQ(WarmupCosine(9, 1, 10, 110), 1);
  EXPECT_FLOAT_EQ(WarmupCosine(10, 1, 10, 110), 1);
  EXPECT_NEAR(WarmupCosine(60, 1, 10, 110), 0.5f, 1e-6);
  EXPECT_NEAR(WarmupCosine(110, 1, 10, 110, 0.1f), 0.1f, 1e-6);
  EXPECT_NEAR(WarmupCosine(500, 1, 10, 110, 0.1f), 0.1f, 1e-6);
}

TEST(WarmupCosineTest, WorksWithoutWarmup) { EXPECT_FLOAT_EQ(WarmupCosine(0, 2, 0, 10), 2); }

TEST(WarmupCosineTest, IsMonotoneAfterWarmup) {
  for (int s = 10; s < 110; ++s) {
    EXPECT_GE(WarmupCosine(s, 1, 10, 110), WarmupCosine(s + 1, 1, 10, 110));
  }
}

TEST(StepDecayTest, DropsEveryStepSize) {
  EXPECT_FLOAT_EQ(StepDecay(0, 1, 10), 1);
  EXPECT_FLOAT_EQ(StepDecay(9, 1, 10), 1);
  EXPECT_FLOAT_EQ(StepDecay(10, 1, 10), 0.1f);
  EXPECT_NEAR(StepDecay(25, 1, 10), 0.01f, 1e-8);
  EXPECT_FLOAT_EQ(StepDecay(5, 2, 5, 0.5f), 1);
}

TEST(OneCycleTest, RisesToMaxThenFallsFarBelowTheStart) {
  const int total = 100;
  EXPECT_NEAR(OneCycle(0, 1, total), 1.0f / 25, 1e-7);
  float peak = 0;
  int peak_step = 0;
  for (int s = 0; s < total; ++s) {
    if (OneCycle(s, 1, total) > peak) {
      peak = OneCycle(s, 1, total);
      peak_step = s;
    }
  }
  EXPECT_FLOAT_EQ(peak, 1);
  EXPECT_EQ(peak_step, 29);
  EXPECT_NEAR(OneCycle(total - 1, 1, total), 1.0f / 25 / 1e4f, 1e-9);
}

TEST(ScheduleDeathTest, RejectsBadArguments) {
  EXPECT_DEATH(WarmupCosine(0, 1, 10, 10), "warmup_steps < total_steps");
  EXPECT_DEATH(StepDecay(0, 1, 0), "step_size");
  EXPECT_DEATH(OneCycle(0, 1, 10, {.pct_start = 1}), "pct_start");
}

}  // namespace
}  // namespace rml::optim

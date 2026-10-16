#ifndef RML_OPTIM_SCHEDULE_H_
#define RML_OPTIM_SCHEDULE_H_

// Learning-rate schedules, as pure functions of the step (0 for the first
// step). Call optimizer.set_lr(Schedule(step, ...)) before each Step().
// https://rayaq.ca/ml-models/learning-rate-schedules

#include <cstdint>

namespace rml::optim {

// Linear warmup from base_lr / warmup_steps to base_lr over the first
// `warmup_steps` steps, then a cosine decay to `min_lr` at `total_steps`,
// holding min_lr after. Warmup keeps the first, poorly-informed Adam steps
// small; the cosine spends most of training at a high rate and anneals at the
// end.
float WarmupCosine(std::int64_t step, float base_lr, std::int64_t warmup_steps,
                   std::int64_t total_steps, float min_lr = 0);

// base_lr * gamma^(step / step_size): drop by `gamma` every `step_size` steps.
float StepDecay(std::int64_t step, float base_lr, std::int64_t step_size, float gamma = 0.1f);

struct OneCycleOptions {
  // Fraction of the steps spent rising to max_lr.
  float pct_start = 0.3f;
  // The cycle starts at max_lr / div_factor ...
  float div_factor = 25;
  // ... and ends at that start value / final_div_factor.
  float final_div_factor = 1e4f;
};

// The one-cycle policy (Smith, 2018): cosine up from a low rate to max_lr,
// then cosine down to far below where it started.
float OneCycle(std::int64_t step, float max_lr, std::int64_t total_steps,
               OneCycleOptions options = {});

}  // namespace rml::optim

#endif  // RML_OPTIM_SCHEDULE_H_

#include "examples/diffusion/diffusion.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/regression.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/optim/schedule.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

// eps(x_t, t) as an MLP on x_t joined with t's sinusoidal features.
class NoisePredictor : public nn::Module {
 public:
  NoisePredictor(std::int64_t embedding_size, std::int64_t hidden_size, random::Generator& gen)
      : embedding_size_(embedding_size),
        in_(Register("in", 2 + embedding_size, hidden_size, gen)),
        hidden_(Register("hidden", hidden_size, hidden_size, gen)),
        out_(Register("out", hidden_size, 2, gen)) {}

  Variable Forward(const Tensor& x, const Tensor& timesteps) {
    const Tensor parts[] = {x, TimestepEmbedding(timesteps, embedding_size_)};
    Variable h = autograd::Silu(in_->Forward(Variable(Concat(parts, 1))));
    h = autograd::Silu(hidden_->Forward(h));
    return out_->Forward(h);
  }

 private:
  std::shared_ptr<nn::Linear> Register(std::string name, std::int64_t in, std::int64_t out,
                                       random::Generator& gen) {
    return RegisterModule(std::move(name), std::make_shared<nn::Linear>(in, out, gen));
  }

  std::int64_t embedding_size_;
  std::shared_ptr<nn::Linear> in_;
  std::shared_ptr<nn::Linear> hidden_;
  std::shared_ptr<nn::Linear> out_;
};

Tensor RandomTimesteps(std::int64_t n, std::int64_t steps, random::Generator& gen) {
  Tensor timesteps = Tensor::Empty(Shape{n}, DType::kI32);
  for (std::int64_t i = 0; i < n; ++i) {
    timesteps.data<std::int32_t>()[i] =
        static_cast<std::int32_t>(gen.UniformInt(static_cast<std::uint64_t>(steps)));
  }
  return timesteps;
}

// Runs the reverse chain from x_T ~ N(0, I) down to x_0.
Tensor Sample(NoisePredictor& model, const NoiseSchedule& schedule, std::int64_t n,
              random::Generator& gen) {
  autograd::NoGradGuard no_grad;
  Tensor x = random::Normal(Shape{n, 2}, gen);
  Tensor timesteps = Tensor::Empty(Shape{n}, DType::kI32);
  for (std::int64_t t = schedule.steps() - 1; t >= 0; --t) {
    for (std::int64_t i = 0; i < n; ++i) {
      timesteps.data<std::int32_t>()[i] = static_cast<std::int32_t>(t);
    }
    const Tensor eps = model.Forward(x, timesteps).value();
    const auto ut = static_cast<std::size_t>(t);
    const float beta = schedule.betas[ut];
    const float eps_scale = beta / std::sqrt(1 - schedule.alpha_bars[ut]);
    const float inv_sqrt_alpha = 1 / std::sqrt(1 - beta);
    const Tensor z = random::Normal(Shape{n, 2}, gen);
    const float noise_scale = t > 0 ? std::sqrt(beta) : 0.0f;
    float* xs = x.data<float>();
    for (std::int64_t i = 0; i < 2 * n; ++i) {
      xs[i] = (xs[i] - eps_scale * eps.data<float>()[i]) * inv_sqrt_alpha +
              noise_scale * z.data<float>()[i];
    }
  }
  return x;
}

}  // namespace

NoiseSchedule LinearNoiseSchedule(std::int64_t steps, float beta_start, float beta_end) {
  RML_CHECK(steps >= 2, "a schedule needs at least two steps");
  RML_CHECK(0 < beta_start && beta_start <= beta_end && beta_end < 1,
            "betas must satisfy 0 < start <= end < 1");
  NoiseSchedule schedule;
  double alpha_bar = 1;
  for (std::int64_t t = 0; t < steps; ++t) {
    const double beta = beta_start + (beta_end - beta_start) * static_cast<double>(t) /
                                         static_cast<double>(steps - 1);
    alpha_bar *= 1 - beta;
    schedule.betas.push_back(static_cast<float>(beta));
    schedule.alpha_bars.push_back(static_cast<float>(alpha_bar));
  }
  return schedule;
}

Tensor AddNoise(const NoiseSchedule& schedule, const Tensor& x0, const Tensor& eps,
                const Tensor& timesteps) {
  RML_CHECK(x0.shape() == eps.shape() && x0.rank() == 2, "x0 and eps must be the same [n, d]");
  RML_CHECK(timesteps.shape() == Shape{x0.shape()[0]}, "one timestep per row");
  const std::int64_t n = x0.shape()[0];
  const std::int64_t d = x0.shape()[1];
  Tensor xt = Tensor::Empty(x0.shape());
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int32_t t = timesteps.data<std::int32_t>()[i];
    RML_CHECK(t >= 0 && t < schedule.steps(), "timestep out of range");
    const float alpha_bar = schedule.alpha_bars[static_cast<std::size_t>(t)];
    const float signal = std::sqrt(alpha_bar);
    const float noise = std::sqrt(1 - alpha_bar);
    for (std::int64_t j = 0; j < d; ++j) {
      xt.data<float>()[i * d + j] =
          signal * x0.data<float>()[i * d + j] + noise * eps.data<float>()[i * d + j];
    }
  }
  return xt;
}

Tensor TimestepEmbedding(const Tensor& timesteps, std::int64_t dim) {
  RML_CHECK(dim > 0 && dim % 2 == 0, "embedding size must be even");
  const std::int64_t n = timesteps.shape()[0];
  const std::int64_t half = dim / 2;
  Tensor out = Tensor::Empty(Shape{n, dim});
  for (std::int64_t i = 0; i < n; ++i) {
    const auto t = static_cast<double>(timesteps.data<std::int32_t>()[i]);
    for (std::int64_t k = 0; k < half; ++k) {
      const double w = std::pow(10000.0, -2.0 * static_cast<double>(k) / static_cast<double>(dim));
      out.data<float>()[i * dim + k] = static_cast<float>(std::sin(t * w));
      out.data<float>()[i * dim + half + k] = static_cast<float>(std::cos(t * w));
    }
  }
  return out;
}

Tensor MakeRingData(std::int64_t n, std::uint64_t seed) {
  random::Generator gen(seed, /*stream=*/11);
  Tensor points = random::Normal(Shape{n, 2}, gen, 0, kRingStddev);
  for (std::int64_t i = 0; i < n; ++i) {
    const double angle = 2 * std::numbers::pi * static_cast<double>(gen.UniformInt(kRingModes)) /
                         static_cast<double>(kRingModes);
    points.data<float>()[2 * i] += kRingRadius * static_cast<float>(std::cos(angle));
    points.data<float>()[2 * i + 1] += kRingRadius * static_cast<float>(std::sin(angle));
  }
  return points;
}

std::int64_t NearestRingMode(float x, float y) {
  for (std::int64_t k = 0; k < kRingModes; ++k) {
    const double angle =
        2 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(kRingModes);
    const double dx = x - kRingRadius * std::cos(angle);
    const double dy = y - kRingRadius * std::sin(angle);
    if (dx * dx + dy * dy <= 9.0 * kRingStddev * kRingStddev) return k;
  }
  return -1;
}

float NearRingModeFraction(const Tensor& points, std::vector<float>* mode_share) {
  const std::int64_t n = points.shape()[0];
  std::vector<std::int64_t> counts(kRingModes);
  std::int64_t near = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t mode =
        NearestRingMode(points.data<float>()[2 * i], points.data<float>()[2 * i + 1]);
    if (mode < 0) continue;
    ++near;
    ++counts[static_cast<std::size_t>(mode)];
  }
  if (mode_share != nullptr) {
    mode_share->clear();
    for (const std::int64_t count : counts) {
      mode_share->push_back(near > 0 ? static_cast<float>(count) / static_cast<float>(near) : 0);
    }
  }
  return static_cast<float>(near) / static_cast<float>(n);
}

DiffusionResult TrainDiffusion(const DiffusionOptions& options) {
  const NoiseSchedule schedule =
      LinearNoiseSchedule(options.steps, options.beta_start, options.beta_end);
  random::Generator init(options.seed, /*stream=*/12);
  NoisePredictor model(options.embedding_size, options.hidden_size, init);
  random::Generator gen(options.seed, /*stream=*/13);

  optim::AdamW optimizer(model.Parameters(), {.lr = options.lr});
  data::TensorDataset dataset({MakeRingData(options.train_size, options.seed)});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});

  const std::int64_t total_steps = options.epochs * loader.num_batches();
  std::int64_t step = 0;
  DiffusionResult result;
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    loader.StartEpoch(epoch);
    double loss_sum = 0;
    std::int64_t batches = 0;
    while (loader.Next(batch)) {
      const std::int64_t n = batch[0].shape()[0];
      const Tensor timesteps = RandomTimesteps(n, options.steps, gen);
      const Tensor eps = random::Normal(Shape{n, 2}, gen);
      optimizer.set_lr(optim::WarmupCosine(step++, options.lr, total_steps / 50, total_steps));
      optimizer.ZeroGrad();
      const Variable loss = losses::MseLoss(
          model.Forward(AddNoise(schedule, batch[0], eps, timesteps), timesteps), eps);
      loss.Backward();
      optimizer.Step();
      loss_sum += loss.Item();
      ++batches;
    }
    result.epoch_loss.push_back(static_cast<float>(loss_sum / static_cast<double>(batches)));
  }

  result.samples = Sample(model, schedule, options.num_samples, gen);
  result.near_mode_fraction = NearRingModeFraction(result.samples, &result.mode_share);
  result.baseline_near_mode_fraction =
      NearRingModeFraction(random::Normal(Shape{options.num_samples, 2}, gen), nullptr);
  return result;
}

}  // namespace rml::examples

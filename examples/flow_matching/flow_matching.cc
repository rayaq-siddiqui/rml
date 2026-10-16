#include "examples/flow_matching/flow_matching.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "examples/diffusion/diffusion.h"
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

// v(x_t, t) as an MLP on x_t joined with t's Fourier features.
class VelocityPredictor : public nn::Module {
 public:
  VelocityPredictor(std::int64_t embedding_size, std::int64_t hidden_size, random::Generator& gen)
      : embedding_size_(embedding_size),
        in_(Register("in", 2 + embedding_size, hidden_size, gen)),
        hidden_(Register("hidden", hidden_size, hidden_size, gen)),
        out_(Register("out", hidden_size, 2, gen)) {}

  Variable Forward(const Tensor& x, const Tensor& t) {
    const Tensor parts[] = {x, TimeFeatures(t, embedding_size_)};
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

}  // namespace

Tensor InterpolatePath(const Tensor& x0, const Tensor& x1, const Tensor& t) {
  RML_CHECK(x0.shape() == x1.shape() && x0.rank() == 2, "x0 and x1 must be the same [n, d]");
  RML_CHECK(t.shape() == Shape{x0.shape()[0]}, "one time per row");
  const std::int64_t n = x0.shape()[0];
  const std::int64_t d = x0.shape()[1];
  Tensor xt = Tensor::Empty(x0.shape());
  for (std::int64_t i = 0; i < n; ++i) {
    const float ti = t.data<float>()[i];
    for (std::int64_t j = 0; j < d; ++j) {
      xt.data<float>()[i * d + j] =
          (1 - ti) * x0.data<float>()[i * d + j] + ti * x1.data<float>()[i * d + j];
    }
  }
  return xt;
}

Tensor TimeFeatures(const Tensor& t, std::int64_t dim) {
  RML_CHECK(dim > 0 && dim % 2 == 0, "feature size must be even");
  const std::int64_t n = t.shape()[0];
  const std::int64_t half = dim / 2;
  Tensor out = Tensor::Empty(Shape{n, dim});
  for (std::int64_t i = 0; i < n; ++i) {
    const auto ti = static_cast<double>(t.data<float>()[i]);
    for (std::int64_t k = 0; k < half; ++k) {
      const double w = std::numbers::pi * std::ldexp(1.0, static_cast<int>(k));
      out.data<float>()[i * dim + k] = static_cast<float>(std::sin(w * ti));
      out.data<float>()[i * dim + half + k] = static_cast<float>(std::cos(w * ti));
    }
  }
  return out;
}

Tensor IntegrateEuler(const VelocityField& velocity, Tensor x, std::int64_t steps) {
  RML_CHECK(steps >= 1, "integration needs at least one step");
  const float h = 1.0f / static_cast<float>(steps);
  for (std::int64_t k = 0; k < steps; ++k) {
    const Tensor v = velocity(x, static_cast<float>(k) * h);
    RML_CHECK(v.shape() == x.shape(), "the velocity must match x's shape");
    for (std::int64_t i = 0; i < x.numel(); ++i) x.data<float>()[i] += h * v.data<float>()[i];
  }
  return x;
}

FlowMatchingResult TrainFlowMatching(const FlowMatchingOptions& options) {
  RML_CHECK(!options.sample_steps.empty(), "give at least one Euler step count");
  random::Generator init(options.seed, /*stream=*/15);
  VelocityPredictor model(options.embedding_size, options.hidden_size, init);
  random::Generator gen(options.seed, /*stream=*/16);

  optim::AdamW optimizer(model.Parameters(), {.lr = options.lr});
  data::TensorDataset dataset({MakeRingData(options.train_size, options.seed)});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});

  const std::int64_t total_steps = options.epochs * loader.num_batches();
  std::int64_t step = 0;
  FlowMatchingResult result;
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    loader.StartEpoch(epoch);
    double loss_sum = 0;
    std::int64_t batches = 0;
    while (loader.Next(batch)) {
      const Tensor& x1 = batch[0];
      const std::int64_t n = x1.shape()[0];
      const Tensor x0 = random::Normal(Shape{n, 2}, gen);
      const Tensor t = random::Uniform(Shape{n}, gen);
      optimizer.set_lr(optim::WarmupCosine(step++, options.lr, total_steps / 50, total_steps));
      optimizer.ZeroGrad();
      const Variable loss =
          losses::MseLoss(model.Forward(InterpolatePath(x0, x1, t), t), Sub(x1, x0));
      loss.Backward();
      optimizer.Step();
      loss_sum += loss.Item();
      ++batches;
    }
    result.epoch_loss.push_back(static_cast<float>(loss_sum / static_cast<double>(batches)));
  }

  autograd::NoGradGuard no_grad;
  const VelocityField velocity = [&model](const Tensor& x, float t) {
    return model.Forward(x, Tensor::Full(Shape{x.shape()[0]}, t)).value();
  };
  const Tensor noise = random::Normal(Shape{options.num_samples, 2}, gen);
  const std::int64_t most_steps =
      *std::max_element(options.sample_steps.begin(), options.sample_steps.end());
  for (const std::int64_t steps : options.sample_steps) {
    Tensor samples = IntegrateEuler(velocity, noise.Clone(), steps);
    const bool most = steps == most_steps;
    result.near_mode_fraction.push_back(
        NearRingModeFraction(samples, most ? &result.mode_share : nullptr));
    if (most) result.samples = std::move(samples);
  }
  return result;
}

}  // namespace rml::examples

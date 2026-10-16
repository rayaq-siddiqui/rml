#include "examples/gan/gan.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "examples/diffusion/diffusion.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/losses/classification.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

// Two hidden SiLU layers; used for both players.
class Mlp : public nn::Module {
 public:
  Mlp(std::int64_t in, std::int64_t hidden, std::int64_t out, random::Generator& gen)
      : in_(Register("in", in, hidden, gen)),
        hidden_(Register("hidden", hidden, hidden, gen)),
        out_(Register("out", hidden, out, gen)) {}

  Variable Forward(const Variable& x) {
    Variable h = autograd::Silu(in_->Forward(x));
    h = autograd::Silu(hidden_->Forward(h));
    return out_->Forward(h);
  }

 private:
  std::shared_ptr<nn::Linear> Register(std::string name, std::int64_t in, std::int64_t out,
                                       random::Generator& gen) {
    return RegisterModule(std::move(name), std::make_shared<nn::Linear>(in, out, gen));
  }

  std::shared_ptr<nn::Linear> in_;
  std::shared_ptr<nn::Linear> hidden_;
  std::shared_ptr<nn::Linear> out_;
};

GanSnapshot Snapshot(std::int64_t step, Mlp& generator, const Tensor& noise) {
  autograd::NoGradGuard no_grad;
  std::vector<float> share;
  GanSnapshot snapshot{.step = step};
  snapshot.near_mode_fraction =
      NearRingModeFraction(generator.Forward(Variable(noise)).value(), &share);
  snapshot.largest_mode_share = *std::max_element(share.begin(), share.end());
  return snapshot;
}

}  // namespace

Variable DiscriminatorLoss(const Variable& real_logits, const Variable& fake_logits) {
  return autograd::Add(losses::BinaryCrossEntropyWithLogits(
                           real_logits, Tensor::Full(real_logits.value().shape(), 1.0f)),
                       losses::BinaryCrossEntropyWithLogits(
                           fake_logits, Tensor::Zeros(fake_logits.value().shape())));
}

Variable GeneratorLoss(const Variable& fake_logits) {
  return losses::BinaryCrossEntropyWithLogits(fake_logits,
                                              Tensor::Full(fake_logits.value().shape(), 1.0f));
}

GanResult TrainGan(const GanOptions& options) {
  RML_CHECK(options.steps > 0 && options.batch_size > 0 && options.snapshot_every > 0,
            "steps, batch size and snapshot interval must be positive");
  random::Generator init(options.seed, /*stream=*/17);
  Mlp generator(options.latent_size, options.hidden_size, 2, init);
  Mlp discriminator(2, options.hidden_size, 1, init);
  random::Generator gen(options.seed, /*stream=*/18);
  optim::Adam g_optimizer(generator.Parameters(), {.lr = options.lr, .beta1 = options.beta1});
  optim::Adam d_optimizer(discriminator.Parameters(), {.lr = options.lr, .beta1 = options.beta1});

  const Tensor eval_noise = random::Normal(Shape{options.num_samples, options.latent_size}, gen);
  GanResult result;
  double d_sum = 0;
  double g_sum = 0;
  for (std::int64_t step = 0; step < options.steps; ++step) {
    const Tensor real = MakeRingData(options.batch_size, gen.NextU64());
    const Shape latent{options.batch_size, options.latent_size};

    // The fake batch is detached so the discriminator step leaves G alone.
    const Tensor fake = generator.Forward(Variable(random::Normal(latent, gen))).value();
    d_optimizer.ZeroGrad();
    const Variable d_loss = DiscriminatorLoss(discriminator.Forward(Variable(real)),
                                              discriminator.Forward(Variable(fake)));
    d_loss.Backward();
    d_optimizer.Step();

    // Backward also fills D's gradients; d_optimizer.ZeroGrad clears them
    // before D's next step.
    g_optimizer.ZeroGrad();
    const Variable g_loss = GeneratorLoss(
        discriminator.Forward(generator.Forward(Variable(random::Normal(latent, gen)))));
    g_loss.Backward();
    g_optimizer.Step();

    d_sum += d_loss.Item();
    g_sum += g_loss.Item();
    if ((step + 1) % 100 == 0 || step + 1 == options.steps) {
      const double count = static_cast<double>(step % 100 + 1);
      result.discriminator_loss.push_back(static_cast<float>(d_sum / count));
      result.generator_loss.push_back(static_cast<float>(g_sum / count));
      d_sum = 0;
      g_sum = 0;
    }
    if ((step + 1) % options.snapshot_every == 0 || step + 1 == options.steps) {
      result.snapshots.push_back(Snapshot(step + 1, generator, eval_noise));
    }
  }

  autograd::NoGradGuard no_grad;
  result.samples = generator.Forward(Variable(eval_noise)).value();
  result.near_mode_fraction = NearRingModeFraction(result.samples, &result.mode_share);
  for (const float share : result.mode_share) {
    if (share >= 0.02f) ++result.modes_covered;
  }
  return result;
}

}  // namespace rml::examples

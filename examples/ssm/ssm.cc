#include "examples/ssm/ssm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "examples/rnn/rnn.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/regression.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

class SsmRegressor : public nn::Module {
 public:
  SsmRegressor(const SsmOptions& options, random::Generator& gen)
      : encode_in_(Register("encode_in", 2, options.hidden_size, gen)),
        encode_out_(Register("encode_out", options.hidden_size, options.state_size, gen)),
        read_in_(Register("read_in", options.state_size, options.hidden_size, gen)),
        read_out_(Register("read_out", options.hidden_size, 1, gen)) {
    // a = exp(-exp(log_rate)); rates spread log-uniformly over timescales
    // 1 / rate from 1 to 1000 steps so some channel starts near each memory.
    const std::int64_t n = options.state_size;
    Tensor log_rate = Tensor::Empty(Shape{n});
    for (std::int64_t i = 0; i < n; ++i) {
      const double fraction = n > 1 ? static_cast<double>(i) / static_cast<double>(n - 1) : 0;
      log_rate.data<float>()[i] = static_cast<float>(-fraction * std::log(1000.0));
    }
    log_rate_ = RegisterParameter("log_rate", log_rate);
  }

  Variable Decays() const { return autograd::Exp(autograd::Neg(autograd::Exp(log_rate_))); }

  // inputs [batch, time, 2] to predictions [batch, 1].
  Variable Forward(const Tensor& inputs) {
    const Variable u = encode_out_->Forward(autograd::Gelu(encode_in_->Forward(Variable(inputs))));
    const Variable states = DiagonalScan(u, Decays());
    const Variable last = autograd::Select(states, 1, inputs.shape()[1] - 1);
    return read_out_->Forward(autograd::Gelu(read_in_->Forward(last)));
  }

 private:
  std::shared_ptr<nn::Linear> Register(const char* name, std::int64_t in, std::int64_t out,
                                       random::Generator& gen) {
    return RegisterModule(name, std::make_shared<nn::Linear>(in, out, gen));
  }

  std::shared_ptr<nn::Linear> encode_in_;
  std::shared_ptr<nn::Linear> encode_out_;
  std::shared_ptr<nn::Linear> read_in_;
  std::shared_ptr<nn::Linear> read_out_;
  Variable log_rate_;
};

}  // namespace

Variable DiagonalScan(const Variable& u, const Variable& a) {
  RML_CHECK(u.value().rank() == 3, "u must be [batch, time, N]");
  RML_CHECK(a.value().shape() == Shape{u.value().shape()[2]}, "one decay per channel");
  const std::int64_t time = u.value().shape()[1];
  std::vector<Variable> states;
  states.reserve(static_cast<std::size_t>(time));
  Variable h = autograd::Select(u, 1, 0);
  states.push_back(autograd::Unsqueeze(h, 1));
  for (std::int64_t t = 1; t < time; ++t) {
    h = autograd::Add(autograd::Mul(h, a), autograd::Select(u, 1, t));
    states.push_back(autograd::Unsqueeze(h, 1));
  }
  return autograd::Concat(states, 1);
}

Tensor DiagonalConvolution(const Tensor& u, const Tensor& a) {
  RML_CHECK(u.rank() == 3 && a.shape() == Shape{u.shape()[2]}, "u [batch, time, N], a [N]");
  const std::int64_t batch = u.shape()[0];
  const std::int64_t time = u.shape()[1];
  const std::int64_t n = u.shape()[2];
  const Tensor source = u.Contiguous();
  Tensor h = Tensor::Zeros(u.shape());
  for (std::int64_t b = 0; b < batch; ++b) {
    for (std::int64_t t = 0; t < time; ++t) {
      for (std::int64_t c = 0; c < n; ++c) {
        double sum = 0;
        for (std::int64_t s = 0; s <= t; ++s) {
          sum += std::pow(static_cast<double>(a.data<float>()[c]), static_cast<double>(t - s)) *
                 source.data<float>()[(b * time + s) * n + c];
        }
        h.data<float>()[(b * time + t) * n + c] = static_cast<float>(sum);
      }
    }
  }
  return h;
}

SsmResult TrainSsm(const SsmOptions& options) {
  const AddingProblem train = MakeAddingProblem(options.train_size, options.length, options.seed);
  const AddingProblem test =
      MakeAddingProblem(options.test_size, options.length, options.seed + 1000);
  random::Generator init(options.seed, /*stream=*/23);
  SsmRegressor model(options, init);
  optim::Adam optimizer(model.Parameters(), {.lr = options.lr});
  data::TensorDataset dataset({train.inputs, train.targets});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});

  SsmResult result;
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    loader.StartEpoch(epoch);
    double loss_sum = 0;
    std::int64_t batches = 0;
    while (loader.Next(batch)) {
      optimizer.ZeroGrad();
      const Variable loss = losses::MseLoss(model.Forward(batch[0]), batch[1]);
      loss.Backward();
      optimizer.Step();
      loss_sum += loss.Item();
      ++batches;
    }
    result.epoch_loss.push_back(static_cast<float>(loss_sum / static_cast<double>(batches)));
  }

  autograd::NoGradGuard no_grad;
  result.test_mse = losses::MseLoss(model.Forward(test.inputs), test.targets).Item();
  const Tensor decays = model.Decays().value();
  result.decays.assign(decays.data<float>(), decays.data<float>() + decays.numel());
  std::sort(result.decays.begin(), result.decays.end());
  return result;
}

}  // namespace rml::examples

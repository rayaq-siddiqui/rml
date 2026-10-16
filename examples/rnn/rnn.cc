#include "examples/rnn/rnn.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/regression.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/nn/recurrent.h"
#include "rml/optim/adam.h"
#include "rml/optim/clip.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

// A recurrent layer read out by a linear head on its last hidden state.
class SequenceRegressor : public nn::UnaryModule {
 public:
  SequenceRegressor(std::shared_ptr<nn::UnaryModule> recurrent, std::int64_t hidden_size,
                    random::Generator& gen)
      : recurrent_(RegisterModule("recurrent", std::move(recurrent))),
        head_(RegisterModule("head", std::make_shared<nn::Linear>(hidden_size, 1, gen))) {}

  Variable Forward(const Variable& x) override {
    const Variable states = recurrent_->Forward(x);
    return head_->Forward(autograd::Select(states, 1, states.dim(1) - 1));
  }

 private:
  std::shared_ptr<nn::UnaryModule> recurrent_;
  std::shared_ptr<nn::Linear> head_;
};

float TestMse(SequenceRegressor& model, const AddingProblem& data) {
  autograd::NoGradGuard no_grad;
  return losses::MseLoss(model.Forward(Variable(data.inputs)), data.targets).Item();
}

std::vector<float> Train(SequenceRegressor& model, const AddingProblem& train,
                         const RnnOptions& options) {
  const std::vector<Variable> params = model.Parameters();
  optim::AdamW optimizer(params, {.lr = options.lr});
  data::TensorDataset dataset({train.inputs, train.targets});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});
  std::vector<float> epoch_loss;
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    loader.StartEpoch(epoch);
    double loss_sum = 0;
    std::int64_t batches = 0;
    while (loader.Next(batch)) {
      optimizer.ZeroGrad();
      const Variable loss = losses::MseLoss(model.Forward(Variable(batch[0])), batch[1]);
      loss.Backward();
      optim::ClipGradNorm(params, options.max_grad_norm);
      optimizer.Step();
      loss_sum += loss.Item();
      ++batches;
    }
    epoch_loss.push_back(static_cast<float>(loss_sum / static_cast<double>(batches)));
  }
  return epoch_loss;
}

}  // namespace

AddingProblem MakeAddingProblem(std::int64_t n, std::int64_t length, std::uint64_t seed) {
  random::Generator gen(seed, /*stream=*/5);
  AddingProblem data{Tensor::Zeros(Shape{n, length, 2}), Tensor::Empty(Shape{n, 1})};
  const std::int64_t half = length / 2;
  for (std::int64_t i = 0; i < n; ++i) {
    float* sequence = data.inputs.data<float>() + i * length * 2;
    for (std::int64_t t = 0; t < length; ++t) sequence[2 * t] = gen.NextFloat();
    const auto first = static_cast<std::int64_t>(gen.UniformInt(static_cast<std::uint64_t>(half)));
    const auto second =
        half + static_cast<std::int64_t>(gen.UniformInt(static_cast<std::uint64_t>(length - half)));
    sequence[2 * first + 1] = 1.0f;
    sequence[2 * second + 1] = 1.0f;
    data.targets.data<float>()[i] = sequence[2 * first] + sequence[2 * second];
  }
  return data;
}

RnnResult TrainRnnAndLstm(const RnnOptions& options) {
  const AddingProblem train =
      MakeAddingProblem(options.train_size, options.length, options.seed * 2);
  const AddingProblem test =
      MakeAddingProblem(options.test_size, options.length, options.seed * 2 + 1);

  random::Generator init(options.seed, /*stream=*/6);
  SequenceRegressor lstm(std::make_shared<nn::Lstm>(2, options.hidden_size, init),
                         options.hidden_size, init);
  SequenceRegressor rnn(std::make_shared<nn::Rnn>(2, options.hidden_size, init),
                        options.hidden_size, init);

  RnnResult result;
  result.lstm_epoch_loss = Train(lstm, train, options);
  result.rnn_epoch_loss = Train(rnn, train, options);
  result.lstm_test_mse = TestMse(lstm, test);
  result.rnn_test_mse = TestMse(rnn, test);
  return result;
}

}  // namespace rml::examples

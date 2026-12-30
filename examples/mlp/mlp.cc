#include "examples/mlp/mlp.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/classification.h"
#include "rml/nn/activation.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

constexpr float kStrokeDensity = 0.3f;
constexpr float kFlipProbability = 0.15f;
constexpr float kPixelNoise = 0.4f;

float Accuracy(nn::Sequential& model, const Digits& digits) {
  autograd::NoGradGuard no_grad;
  const Tensor logits = model.Forward(Variable(digits.images)).value();
  const Tensor predicted = ArgMax(logits, -1);
  std::int64_t correct = 0;
  for (std::int64_t i = 0; i < digits.labels.numel(); ++i) {
    correct += predicted.data<std::int64_t>()[i] == digits.labels.data<std::int32_t>()[i];
  }
  return static_cast<float>(correct) / static_cast<float>(digits.labels.numel());
}

}  // namespace

Digits SyntheticDigits(std::int64_t n, std::uint64_t pattern_seed, std::uint64_t sample_seed) {
  random::Generator pattern_gen(pattern_seed);
  std::vector<float> prototypes(kDigitClasses * kDigitPixels);
  for (float& p : prototypes) p = pattern_gen.NextFloat() < kStrokeDensity ? 1.0f : 0.0f;

  random::Generator gen(sample_seed, /*stream=*/1);
  Digits digits{Tensor::Empty(Shape{n, kDigitPixels}), Tensor::Empty(Shape{n}, DType::kI32)};
  float* pixels = digits.images.data<float>();
  for (std::int64_t i = 0; i < n; ++i) {
    const auto label = static_cast<std::int32_t>(gen.UniformInt(kDigitClasses));
    digits.labels.data<std::int32_t>()[i] = label;
    for (std::int64_t j = 0; j < kDigitPixels; ++j) {
      float p = prototypes[label * kDigitPixels + j];
      if (gen.NextFloat() < kFlipProbability) p = 1 - p;
      pixels[i * kDigitPixels + j] = p + kPixelNoise * gen.NextNormal();
    }
  }
  return digits;
}

MlpResult TrainMlp(const MlpOptions& options) {
  const Digits train = SyntheticDigits(options.train_size, options.seed, options.seed * 2);
  const Digits test = SyntheticDigits(options.test_size, options.seed, options.seed * 2 + 1);

  random::Generator init(options.seed, /*stream=*/2);
  nn::Sequential model({
      std::make_shared<nn::Linear>(kDigitPixels, options.hidden, init),
      std::make_shared<nn::Relu>(),
      std::make_shared<nn::Linear>(options.hidden, options.hidden, init),
      std::make_shared<nn::Relu>(),
      std::make_shared<nn::Linear>(options.hidden, kDigitClasses, init),
  });
  optim::AdamW optimizer(model.Parameters(),
                         {.lr = options.lr, .weight_decay = options.weight_decay});

  data::TensorDataset dataset({train.images, train.labels});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});
  MlpResult result;
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    loader.StartEpoch(epoch);
    double loss_sum = 0;
    std::int64_t batches = 0;
    while (loader.Next(batch)) {
      optimizer.ZeroGrad();
      const Variable loss =
          losses::CrossEntropyWithLogits(model.Forward(Variable(batch[0])), batch[1]);
      loss.Backward();
      optimizer.Step();
      loss_sum += loss.Item();
      ++batches;
    }
    result.epoch_loss.push_back(static_cast<float>(loss_sum / static_cast<double>(batches)));
  }
  result.train_accuracy = Accuracy(model, train);
  result.test_accuracy = Accuracy(model, test);
  return result;
}

}  // namespace rml::examples

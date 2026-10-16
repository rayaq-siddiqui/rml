#include "examples/cnn/cnn.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/classification.h"
#include "rml/nn/activation.h"
#include "rml/nn/conv.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

constexpr std::int64_t kGlyphSize = 4;
constexpr float kPixelNoise = 0.35f;

constexpr const char* kGlyphPatterns[kGlyphClasses][kGlyphSize] = {
    {"....", "####", "....", "...."},  // horizontal bar
    {".#..", ".#..", ".#..", ".#.."},  // vertical bar
    {"#...", ".#..", "..#.", "...#"},  // diagonal
    {"...#", "..#.", ".#..", "#..."},  // anti-diagonal
    {".#..", "###.", ".#..", "...."},  // cross
    {"###.", "#.#.", "###.", "...."},  // ring
};

std::int64_t CountParameters(nn::Module& model) {
  std::int64_t total = 0;
  for (const Variable& p : model.Parameters()) total += p.value().numel();
  return total;
}

float Accuracy(nn::Sequential& model, const Glyphs& glyphs, bool flatten_input) {
  autograd::NoGradGuard no_grad;
  const std::int64_t n = glyphs.labels.numel();
  const Tensor input =
      flatten_input ? glyphs.images.Reshape({n, kGlyphImageSize * kGlyphImageSize}) : glyphs.images;
  const Tensor predicted = ArgMax(model.Forward(Variable(input)).value(), -1);
  std::int64_t correct = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    correct += predicted.data<std::int32_t>()[i] == glyphs.labels.data<std::int32_t>()[i];
  }
  return static_cast<float>(correct) / static_cast<float>(n);
}

std::vector<float> Train(nn::Sequential& model, const Glyphs& train, const CnnOptions& options,
                         bool flatten_input) {
  optim::AdamW optimizer(model.Parameters(), {.lr = options.lr});
  const std::int64_t n = train.labels.numel();
  const Tensor images =
      flatten_input ? train.images.Reshape({n, kGlyphImageSize * kGlyphImageSize}) : train.images;
  data::TensorDataset dataset({images, train.labels});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});
  std::vector<float> epoch_loss;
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
    epoch_loss.push_back(static_cast<float>(loss_sum / static_cast<double>(batches)));
  }
  return epoch_loss;
}

}  // namespace

Glyphs SyntheticGlyphs(std::int64_t n, std::uint64_t seed) {
  random::Generator gen(seed, /*stream=*/3);
  const std::int64_t s = kGlyphImageSize;
  Glyphs glyphs{Tensor::Empty(Shape{n, 1, s, s}), Tensor::Empty(Shape{n}, DType::kI32)};
  float* pixels = glyphs.images.data<float>();
  for (std::int64_t i = 0; i < n; ++i) {
    const auto label = static_cast<std::int32_t>(gen.UniformInt(kGlyphClasses));
    glyphs.labels.data<std::int32_t>()[i] = label;
    const auto top = static_cast<std::int64_t>(gen.UniformInt(s - kGlyphSize + 1));
    const auto left = static_cast<std::int64_t>(gen.UniformInt(s - kGlyphSize + 1));
    float* image = pixels + i * s * s;
    for (std::int64_t p = 0; p < s * s; ++p) image[p] = kPixelNoise * gen.NextNormal();
    for (std::int64_t r = 0; r < kGlyphSize; ++r) {
      for (std::int64_t c = 0; c < kGlyphSize; ++c) {
        if (kGlyphPatterns[label][r][c] == '#') image[(top + r) * s + left + c] += 1.0f;
      }
    }
  }
  return glyphs;
}

CnnResult TrainCnnAndMlp(const CnnOptions& options) {
  const Glyphs train = SyntheticGlyphs(options.train_size, options.seed * 2);
  const Glyphs test = SyntheticGlyphs(options.test_size, options.seed * 2 + 1);

  random::Generator init(options.seed, /*stream=*/4);
  // 12x12 -> conv 3x3 -> pool -> 6x6 -> conv 3x3 -> pool -> 3x3.
  nn::Sequential cnn({
      std::make_shared<nn::Conv2d>(1, 8, 3, init, nn::Conv2dOptions{.padding = 1}),
      std::make_shared<nn::Relu>(),
      std::make_shared<nn::MaxPool2d>(2),
      std::make_shared<nn::Conv2d>(8, 16, 3, init, nn::Conv2dOptions{.padding = 1}),
      std::make_shared<nn::Relu>(),
      std::make_shared<nn::MaxPool2d>(2),
      std::make_shared<nn::Flatten>(),
      std::make_shared<nn::Linear>(16 * 3 * 3, kGlyphClasses, init),
  });
  nn::Sequential mlp({
      std::make_shared<nn::Linear>(kGlyphImageSize * kGlyphImageSize, 64, init),
      std::make_shared<nn::Relu>(),
      std::make_shared<nn::Linear>(64, kGlyphClasses, init),
  });

  CnnResult result;
  result.epoch_loss = Train(cnn, train, options, /*flatten_input=*/false);
  Train(mlp, train, options, /*flatten_input=*/true);
  result.cnn_test_accuracy = Accuracy(cnn, test, /*flatten_input=*/false);
  result.mlp_test_accuracy = Accuracy(mlp, test, /*flatten_input=*/true);
  result.cnn_parameters = CountParameters(cnn);
  result.mlp_parameters = CountParameters(mlp);
  return result;
}

}  // namespace rml::examples

#include "examples/distillation/distillation.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/losses/classification.h"
#include "rml/nn/activation.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

constexpr std::int64_t kTaskHidden = 256;
// Scales the true logits; at 2.5 the best possible accuracy is about 70%.
constexpr double kTaskSharpness = 8.0;

std::unique_ptr<nn::Sequential> MakeMlp(std::int64_t in, std::vector<std::int64_t> hidden,
                                        std::int64_t out, random::Generator& gen) {
  std::vector<std::shared_ptr<nn::UnaryModule>> layers;
  for (const std::int64_t width : hidden) {
    layers.push_back(std::make_shared<nn::Linear>(in, width, gen));
    layers.push_back(std::make_shared<nn::Relu>());
    in = width;
  }
  layers.push_back(std::make_shared<nn::Linear>(in, out, gen));
  return std::make_unique<nn::Sequential>(std::move(layers));
}

std::int64_t CountParameters(nn::Module& model) {
  std::int64_t total = 0;
  for (const Variable& p : model.Parameters()) total += p.value().numel();
  return total;
}

Tensor Rows(const std::vector<std::int32_t>& values) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(values.size())}, values);
}

// `loss` maps a batch's logits and row indices to the loss to minimize.
using BatchLoss = std::function<Variable(const Variable& logits, const Tensor& rows)>;

void Fit(nn::Sequential& model, const Tensor& inputs, std::int64_t epochs,
         const TrainingOptions& options, random::Generator& gen, const BatchLoss& loss) {
  optim::AdamW optimizer(model.Parameters(), {.lr = options.lr, .weight_decay = 0});
  const std::int64_t n = inputs.shape()[0];
  const Variable all(inputs);
  for (std::int64_t epoch = 0; epoch < epochs; ++epoch) {
    const std::vector<std::int64_t> order = random::Permutation(n, gen);
    for (std::int64_t start = 0; start < n; start += options.batch_size) {
      std::vector<std::int32_t> batch;
      for (std::int64_t b = start; b < std::min(n, start + options.batch_size); ++b) {
        batch.push_back(static_cast<std::int32_t>(order[static_cast<std::size_t>(b)]));
      }
      const Tensor rows = Rows(batch);
      optimizer.ZeroGrad();
      const Variable value = loss(model.Forward(autograd::IndexSelect(all, 0, rows)), rows);
      value.Backward();
      optimizer.Step();
    }
  }
}

Variable HardLoss(const Variable& logits, const Tensor& rows, const LabelledSet& set) {
  std::vector<std::int32_t> labels;
  const std::int32_t* r = rows.data<std::int32_t>();
  for (std::int64_t i = 0; i < rows.numel(); ++i) {
    labels.push_back(set.labels[static_cast<std::size_t>(r[i])]);
  }
  return losses::CrossEntropyWithLogits(logits, Rows(labels));
}

// The teacher's probabilities at temperature T for every row of `inputs`.
Tensor SoftTargets(nn::Sequential& teacher, const Tensor& inputs, float temperature) {
  autograd::NoGradGuard no_grad;
  return autograd::Softmax(teacher.Forward(Variable(inputs)) / temperature, 1).value();
}

void Train(nn::Sequential& model, const LabelledSet& set, std::int64_t epochs,
           const TrainingOptions& options, random::Generator& gen) {
  Fit(model, set.inputs, epochs, options, gen,
      [&](const Variable& logits, const Tensor& rows) { return HardLoss(logits, rows, set); });
}

void Distill(nn::Sequential& student, const LabelledSet& set, const Tensor& soft_targets,
             float temperature, const TrainingOptions& options, random::Generator& gen) {
  const Variable all_targets(soft_targets);
  Fit(student, set.inputs, options.student_epochs, options, gen,
      [&](const Variable& logits, const Tensor& rows) {
        const Variable targets = autograd::IndexSelect(all_targets, 0, rows);
        const auto b = static_cast<float>(rows.numel());
        const Variable soft =
            autograd::SumAll(targets * autograd::LogSoftmax(logits / temperature, 1)) *
            (-temperature * temperature / b);
        return options.alpha * soft + (1 - options.alpha) * HardLoss(logits, rows, set);
      });
}

ModelScore ScoreProbabilities(const char* name, std::int64_t parameters,
                              const std::vector<double>& log_probabilities,
                              const LabelledSet& test) {
  const std::int64_t n = test.true_probabilities.shape()[0];
  const std::int64_t c = test.true_probabilities.shape()[1];
  const float* truth = test.true_probabilities.data<float>();
  ModelScore score{.name = name, .parameters = parameters};
  for (std::int64_t i = 0; i < n; ++i) {
    const double* row = log_probabilities.data() + i * c;
    const auto predicted = std::max_element(row, row + c) - row;
    const auto bayes = std::max_element(truth + i * c, truth + (i + 1) * c) - (truth + i * c);
    const std::int32_t label = test.labels[static_cast<std::size_t>(i)];
    score.accuracy += predicted == label;
    score.bayes_agreement += predicted == bayes;
    score.cross_entropy -= row[label];
  }
  const auto count = static_cast<double>(n);
  score.accuracy /= count;
  score.bayes_agreement /= count;
  score.cross_entropy /= count;
  return score;
}

ModelScore Score(const char* name, nn::Sequential& model, const LabelledSet& test) {
  autograd::NoGradGuard no_grad;
  const Tensor log_probabilities =
      autograd::LogSoftmax(model.Forward(Variable(test.inputs)), 1).value();
  const float* data = log_probabilities.data<float>();
  return ScoreProbabilities(name, CountParameters(model),
                            std::vector<double>(data, data + log_probabilities.numel()), test);
}

}  // namespace

LabelledSet MakeLabelledSet(const DistillationDataOptions& options, std::int64_t n,
                            std::uint64_t draw) {
  RML_CHECK(n > 0 && options.features > 0 && options.classes > 1, "need examples and classes");
  const std::int64_t d = options.features;
  const std::int64_t c = options.classes;
  random::Generator task(options.seed, /*stream=*/58);
  std::vector<double> w1(static_cast<std::size_t>(d * kTaskHidden));
  std::vector<double> w2(static_cast<std::size_t>(kTaskHidden * c));
  for (double& w : w1) w = task.NextNormal() / std::sqrt(static_cast<double>(d));
  for (double& w : w2) w = kTaskSharpness * task.NextNormal() / std::sqrt(double{kTaskHidden});

  random::Generator gen(options.seed, /*stream=*/59 + 1000 * draw);
  std::vector<float> inputs(static_cast<std::size_t>(n * d));
  std::vector<float> probabilities(static_cast<std::size_t>(n * c));
  LabelledSet set;
  std::vector<double> hidden(kTaskHidden), logits(static_cast<std::size_t>(c));
  for (std::int64_t i = 0; i < n; ++i) {
    float* x = inputs.data() + i * d;
    for (std::int64_t k = 0; k < d; ++k) x[k] = gen.NextNormal();
    for (std::int64_t h = 0; h < kTaskHidden; ++h) {
      double sum = 0;
      for (std::int64_t k = 0; k < d; ++k)
        sum += x[k] * w1[static_cast<std::size_t>(k * kTaskHidden + h)];
      hidden[static_cast<std::size_t>(h)] = std::tanh(sum);
    }
    for (std::int64_t j = 0; j < c; ++j) {
      double sum = 0;
      for (std::int64_t h = 0; h < kTaskHidden; ++h) {
        sum += hidden[static_cast<std::size_t>(h)] * w2[static_cast<std::size_t>(h * c + j)];
      }
      logits[static_cast<std::size_t>(j)] = sum;
    }
    const double top = *std::max_element(logits.begin(), logits.end());
    double total = 0;
    for (double& l : logits) total += (l = std::exp(l - top));
    double u = gen.NextDouble() * total;
    std::int32_t label = static_cast<std::int32_t>(c - 1);
    for (std::int64_t j = 0; j < c; ++j) {
      probabilities[static_cast<std::size_t>(i * c + j)] =
          static_cast<float>(logits[static_cast<std::size_t>(j)] / total);
      if (label == c - 1 && j < c - 1 && (u -= logits[static_cast<std::size_t>(j)]) < 0) {
        label = static_cast<std::int32_t>(j);
      }
    }
    set.labels.push_back(label);
  }
  set.inputs = Tensor::FromValues<float>(Shape{n, d}, inputs);
  set.true_probabilities = Tensor::FromValues<float>(Shape{n, c}, probabilities);
  return set;
}

DistillationResult CompareStudents(const DistillationOptions& options) {
  const DistillationDataOptions& data = options.data;
  const TrainingOptions& training = options.training;
  const LabelledSet labelled = MakeLabelledSet(data, data.teacher_train_size, 0);
  const LabelledSet transfer = MakeLabelledSet(data, data.transfer_size, 1);
  const LabelledSet test = MakeLabelledSet(data, data.test_size, 2);
  random::Generator gen(training.seed, /*stream=*/60);

  DistillationResult result;
  {
    const float* p = test.true_probabilities.data<float>();
    std::vector<double> log_p(static_cast<std::size_t>(test.true_probabilities.numel()));
    for (std::size_t i = 0; i < log_p.size(); ++i) log_p[i] = std::log(double{p[i]});
    result.bayes = ScoreProbabilities("true distribution", 0, log_p, test);
  }

  const auto student = [&] {
    return MakeMlp(data.features, {training.student_hidden}, data.classes, gen);
  };
  auto teacher =
      MakeMlp(data.features, {training.teacher_hidden, training.teacher_hidden}, data.classes, gen);
  Train(*teacher, labelled, training.teacher_epochs, training, gen);
  result.models.push_back(Score("teacher, 20000 labels", *teacher, test));

  auto hard = student();
  Train(*hard, transfer, training.student_epochs, training, gen);
  result.models.push_back(Score("student, 1000 labels", *hard, test));

  auto distilled = student();
  Distill(*distilled, transfer, SoftTargets(*teacher, transfer.inputs, training.temperature),
          training.temperature, training, gen);
  result.models.push_back(Score("student, distilled", *distilled, test));

  auto full = student();
  // As many steps as the 1000-example students take.
  Train(*full, labelled,
        std::max<std::int64_t>(
            1, training.student_epochs * data.transfer_size / data.teacher_train_size),
        training, gen);
  result.models.push_back(Score("student, 20000 labels", *full, test));

  for (const float t : options.temperature_sweep) {
    auto swept = student();
    Distill(*swept, transfer, SoftTargets(*teacher, transfer.inputs, t), t, training, gen);
    result.sweep.push_back({t, Score("", *swept, test).accuracy});
  }
  return result;
}

}  // namespace rml::examples

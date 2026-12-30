#include "examples/finetune/finetune.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "examples/encoder/encoder.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/classification.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

class SequenceClassifier : public nn::Module {
 public:
  SequenceClassifier(std::shared_ptr<TextEncoder> encoder, bool freeze_encoder,
                     random::Generator& gen)
      : encoder_(RegisterModule("encoder", std::move(encoder))),
        head_(RegisterModule("head",
                             std::make_shared<nn::Linear>(encoder_->config().embed_dim, 2, gen))),
        freeze_encoder_(freeze_encoder) {}

  // tokens [n, length] to class logits [n, 2], from the mean hidden state.
  Variable Forward(const Tensor& tokens) {
    Variable pooled;
    if (freeze_encoder_) {
      autograd::NoGradGuard no_grad;
      pooled = Variable(autograd::Mean(encoder_->Encode(tokens), 1).value());
    } else {
      pooled = autograd::Mean(encoder_->Encode(tokens), 1);
    }
    return head_->Forward(pooled);
  }

  std::vector<Variable> TrainableParameters() const {
    return freeze_encoder_ ? head_->Parameters() : Parameters();
  }

  std::int64_t HeadParameters() const { return head_->NumParameters(); }

 private:
  std::shared_ptr<TextEncoder> encoder_;
  std::shared_ptr<nn::Linear> head_;
  bool freeze_encoder_;
};

float TrainAndTest(SequenceClassifier& model, float lr, const PalindromeLabels& train,
                   const PalindromeLabels& test, const FinetuneOptions& options) {
  optim::AdamW optimizer(model.TrainableParameters(), {.lr = lr});
  data::TensorDataset dataset({train.tokens, train.labels});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    loader.StartEpoch(epoch);
    while (loader.Next(batch)) {
      optimizer.ZeroGrad();
      const Variable loss = losses::CrossEntropyWithLogits(model.Forward(batch[0]), batch[1]);
      loss.Backward();
      optimizer.Step();
    }
  }
  autograd::NoGradGuard no_grad;
  const Tensor predicted = ArgMax(model.Forward(test.tokens).value(), -1);
  const std::int64_t n = test.labels.numel();
  std::int64_t correct = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    correct += predicted.data<std::int64_t>()[i] == test.labels.data<std::int32_t>()[i];
  }
  return static_cast<float>(correct) / static_cast<float>(n);
}

}  // namespace

PalindromeLabels MakePalindromeLabels(std::int64_t n, std::int64_t length, std::uint64_t seed) {
  RML_CHECK(n > 0 && length > 0 && length % 2 == 0, "length must be positive and even");
  random::Generator gen(seed, /*stream=*/26);
  PalindromeLabels data{.tokens = Tensor::Empty(Shape{n, length}, DType::kI32),
                        .labels = Tensor::Empty(Shape{n}, DType::kI32)};
  for (std::int64_t i = 0; i < n; ++i) {
    std::int32_t* row = data.tokens.data<std::int32_t>() + i * length;
    for (std::int64_t t = 0; t < length / 2; ++t) {
      row[t] = static_cast<std::int32_t>(gen.UniformInt(kNumSymbols));
      row[length - 1 - t] = row[t];
    }
    const bool palindrome = gen.UniformInt(2) == 1;
    if (!palindrome) {
      const auto t = static_cast<std::int64_t>(gen.UniformInt(static_cast<std::uint64_t>(length)));
      // Adding 1 to kNumSymbols - 1 modulo kNumSymbols always changes it.
      row[t] = static_cast<std::int32_t>(
          (row[t] + 1 + static_cast<std::int32_t>(gen.UniformInt(kNumSymbols - 1))) % kNumSymbols);
    }
    data.labels.data<std::int32_t>()[i] = palindrome ? 1 : 0;
  }
  return data;
}

FinetuneResult CompareFinetuning(const FinetuneOptions& options) {
  const EncoderConfig config;
  random::Generator init(options.seed, /*stream=*/27);
  TextEncoder pretrained(config, init);
  PretrainMaskedLm(pretrained, options.pretrain);

  const PalindromeLabels train =
      MakePalindromeLabels(options.labelled_size, config.length, options.seed * 2);
  const PalindromeLabels test =
      MakePalindromeLabels(options.test_size, config.length, options.seed * 2 + 1);

  FinetuneResult result;
  result.encoder_parameters = pretrained.NumParameters();
  {
    SequenceClassifier scratch(std::make_shared<TextEncoder>(config, init), false, init);
    result.head_parameters = scratch.HeadParameters();
    result.scratch_accuracy = TrainAndTest(scratch, options.scratch_lr, train, test, options);
  }
  {
    auto encoder = std::make_shared<TextEncoder>(config, init);
    nn::CopyParameters(pretrained, *encoder);
    SequenceClassifier probe(encoder, /*freeze_encoder=*/true, init);
    result.probe_accuracy = TrainAndTest(probe, options.probe_lr, train, test, options);
  }
  {
    auto encoder = std::make_shared<TextEncoder>(config, init);
    nn::CopyParameters(pretrained, *encoder);
    SequenceClassifier finetuned(encoder, /*freeze_encoder=*/false, init);
    result.finetune_accuracy = TrainAndTest(finetuned, options.finetune_lr, train, test, options);
  }
  return result;
}

}  // namespace rml::examples

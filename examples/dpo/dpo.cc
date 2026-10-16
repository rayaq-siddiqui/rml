#include "examples/dpo/dpo.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "examples/char_gpt/char_gpt.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/classification.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

constexpr std::int64_t kWidth = 1 + kDigitsPerSequence;

CharGptConfig ModelConfig() {
  return {.vocab_size = kNumDigits + 1,
          .block_size = kDigitsPerSequence,
          .embed_dim = 32,
          .num_heads = 4,
          .num_layers = 2};
}

// Columns [start, end) of an i32 [n, kWidth] tensor, as a contiguous copy.
Tensor Columns(const Tensor& sequences, std::int64_t start, std::int64_t end) {
  const std::int64_t n = sequences.dim(0);
  Tensor out = Tensor::Empty(Shape{n, end - start}, DType::kI32);
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t t = start; t < end; ++t) {
      out.data<std::int32_t>()[i * (end - start) + t - start] =
          sequences.data<std::int32_t>()[i * kWidth + t];
    }
  }
  return out;
}

void PretrainReference(CharGpt& model, const DpoOptions& options) {
  const Tensor corpus = MakeDigitStrings(options.pretrain_size, options.seed);
  data::TensorDataset dataset({Columns(corpus, 0, kWidth - 1), Columns(corpus, 1, kWidth)});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});
  optim::AdamW optimizer(model.Parameters(), {.lr = options.pretrain_lr});
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.pretrain_epochs; ++epoch) {
    loader.StartEpoch(epoch);
    while (loader.Next(batch)) {
      optimizer.ZeroGrad();
      losses::CrossEntropyWithLogits(model.Forward(batch[0]), batch[1]).Backward();
      optimizer.Step();
    }
  }
}

float MeanDigitSum(const Tensor& sequences) {
  double total = 0;
  for (std::int64_t i = 0; i < sequences.dim(0); ++i)
    total += static_cast<double>(DigitSum(sequences, i));
  return static_cast<float>(total / static_cast<double>(sequences.dim(0)));
}

Tensor LogProbs(CharGpt& model, const Tensor& sequences) {
  autograd::NoGradGuard no_grad;
  return SequenceLogProbs(model, sequences).value();
}

void TrainDpo(CharGpt& policy, CharGpt& reference, const PreferencePairs& pairs, float beta,
              const DpoOptions& options) {
  data::TensorDataset dataset({pairs.chosen, pairs.rejected, LogProbs(reference, pairs.chosen),
                               LogProbs(reference, pairs.rejected)});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});
  optim::AdamW optimizer(policy.Parameters(), {.lr = options.dpo_lr, .weight_decay = 0});
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.dpo_epochs; ++epoch) {
    loader.StartEpoch(epoch);
    while (loader.Next(batch)) {
      optimizer.ZeroGrad();
      DpoLoss(SequenceLogProbs(policy, batch[0]), SequenceLogProbs(policy, batch[1]), batch[2],
              batch[3], beta)
          .Backward();
      optimizer.Step();
    }
  }
}

PolicyStats Evaluate(CharGpt& policy, CharGpt& reference, const PreferencePairs& held_out,
                     float beta, const DpoOptions& options) {
  random::Generator gen(options.seed, /*stream=*/30);
  const Tensor samples = SampleSequences(policy, options.eval_samples, gen);
  const Tensor policy_logp = LogProbs(policy, samples);
  const Tensor reference_logp = LogProbs(reference, samples);
  double kl = 0;
  for (std::int64_t i = 0; i < options.eval_samples; ++i) {
    kl += policy_logp.data<float>()[i] - reference_logp.data<float>()[i];
  }
  const Tensor chosen_ratio =
      Sub(LogProbs(policy, held_out.chosen), LogProbs(reference, held_out.chosen));
  const Tensor rejected_ratio =
      Sub(LogProbs(policy, held_out.rejected), LogProbs(reference, held_out.rejected));
  const std::int64_t n = held_out.chosen.dim(0);
  std::int64_t ordered = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    ordered += chosen_ratio.data<float>()[i] > rejected_ratio.data<float>()[i];
  }
  return {.beta = beta,
          .mean_digit_sum = MeanDigitSum(samples),
          .kl_from_reference = static_cast<float>(kl / static_cast<double>(options.eval_samples)),
          .pair_accuracy = static_cast<float>(ordered) / static_cast<float>(n)};
}

}  // namespace

Tensor MakeDigitStrings(std::int64_t n, std::uint64_t seed) {
  RML_CHECK(n > 0, "n must be positive");
  random::Generator gen(seed, /*stream=*/28);
  Tensor out = Tensor::Empty(Shape{n, kWidth}, DType::kI32);
  for (std::int64_t i = 0; i < n; ++i) {
    std::int32_t* row = out.data<std::int32_t>() + i * kWidth;
    row[0] = kBos;
    row[1] = static_cast<std::int32_t>(gen.UniformInt(kNumDigits));
    for (std::int64_t t = 2; t < kWidth; ++t) {
      row[t] = gen.UniformInt(2) == 0 ? (row[t - 1] + 1) % kNumDigits
                                      : static_cast<std::int32_t>(gen.UniformInt(kNumDigits));
    }
  }
  return out;
}

std::int64_t DigitSum(const Tensor& sequences, std::int64_t row) {
  std::int64_t sum = 0;
  for (std::int64_t t = 1; t < kWidth; ++t) sum += sequences.At<std::int32_t>({row, t});
  return sum;
}

Tensor SampleSequences(CharGpt& model, std::int64_t n, random::Generator& gen) {
  autograd::NoGradGuard no_grad;
  Tensor sequences = Tensor::Full(Shape{n, kWidth}, static_cast<float>(kBos), DType::kI32);
  for (std::int64_t t = 1; t < kWidth; ++t) {
    const Tensor logits = model.Forward(Columns(sequences, 0, t)).value();
    for (std::int64_t i = 0; i < n; ++i) {
      // Only digits follow kBos, so it is left out of the distribution.
      std::vector<double> weights(static_cast<std::size_t>(kNumDigits));
      float max_logit = logits.At<float>({i, t - 1, 0});
      for (std::int32_t d = 1; d < kNumDigits; ++d) {
        max_logit = std::max(max_logit, logits.At<float>({i, t - 1, d}));
      }
      double total = 0;
      for (std::int32_t d = 0; d < kNumDigits; ++d) {
        weights[static_cast<std::size_t>(d)] =
            std::exp(logits.At<float>({i, t - 1, d}) - max_logit);
        total += weights[static_cast<std::size_t>(d)];
      }
      double u = gen.NextDouble() * total;
      std::int32_t digit = kNumDigits - 1;
      for (std::int32_t d = 0; d < kNumDigits; ++d) {
        u -= weights[static_cast<std::size_t>(d)];
        if (u < 0) {
          digit = d;
          break;
        }
      }
      sequences.data<std::int32_t>()[i * kWidth + t] = digit;
    }
  }
  return sequences;
}

Variable SequenceLogProbs(CharGpt& model, const Tensor& sequences) {
  RML_CHECK(sequences.rank() == 2 && sequences.dim(1) == kWidth, "sequences must be [n, 9]");
  const std::int64_t n = sequences.dim(0);
  const std::int64_t vocab = kNumDigits + 1;
  Tensor next_token = Tensor::Zeros(Shape{n, kDigitsPerSequence, vocab});
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t t = 0; t < kDigitsPerSequence; ++t) {
      next_token.data<float>()[(i * kDigitsPerSequence + t) * vocab +
                               sequences.data<std::int32_t>()[i * kWidth + t + 1]] = 1;
    }
  }
  const Variable log_probs =
      autograd::LogSoftmax(model.Forward(Columns(sequences, 0, kWidth - 1)), 2);
  return autograd::Sum(autograd::Sum(log_probs * Variable(next_token), 2), 1);
}

Variable DpoLoss(const Variable& policy_chosen, const Variable& policy_rejected,
                 const Tensor& reference_chosen, const Tensor& reference_rejected, float beta) {
  const Variable margin = (policy_chosen - Variable(reference_chosen)) -
                          (policy_rejected - Variable(reference_rejected));
  // -log sigmoid(z) is binary cross-entropy against a target of 1.
  return losses::BinaryCrossEntropyWithLogits(margin * beta,
                                              Tensor::Full(margin.value().shape(), 1));
}

PreferencePairs MakePreferencePairs(CharGpt& model, std::int64_t n, random::Generator& gen) {
  RML_CHECK(n > 0, "n must be positive");
  std::vector<std::int32_t> chosen;
  std::vector<std::int32_t> rejected;
  while (static_cast<std::int64_t>(chosen.size()) < n * kWidth) {
    const Tensor a = SampleSequences(model, n, gen);
    const Tensor b = SampleSequences(model, n, gen);
    for (std::int64_t i = 0; i < n && static_cast<std::int64_t>(chosen.size()) < n * kWidth; ++i) {
      const std::int64_t sum_a = DigitSum(a, i);
      const std::int64_t sum_b = DigitSum(b, i);
      if (sum_a == sum_b) continue;
      const std::int32_t* better = (sum_a > sum_b ? a : b).data<std::int32_t>() + i * kWidth;
      const std::int32_t* worse = (sum_a > sum_b ? b : a).data<std::int32_t>() + i * kWidth;
      chosen.insert(chosen.end(), better, better + kWidth);
      rejected.insert(rejected.end(), worse, worse + kWidth);
    }
  }
  return {.chosen = Tensor::FromValues<std::int32_t>(Shape{n, kWidth}, chosen),
          .rejected = Tensor::FromValues<std::int32_t>(Shape{n, kWidth}, rejected)};
}

DpoResult RunDpo(const DpoOptions& options) {
  random::Generator init(options.seed, /*stream=*/29);
  CharGpt reference(ModelConfig(), init);
  PretrainReference(reference, options);

  random::Generator pairs_gen(options.seed, /*stream=*/31);
  const PreferencePairs pairs = MakePreferencePairs(reference, options.num_pairs, pairs_gen);
  const PreferencePairs held_out =
      MakePreferencePairs(reference, options.eval_samples / 2, pairs_gen);

  DpoResult result;
  result.parameters = reference.NumParameters();
  {
    random::Generator gen(options.seed, /*stream=*/30);
    result.reference_digit_sum =
        MeanDigitSum(SampleSequences(reference, options.eval_samples, gen));
  }
  for (float beta : options.betas) {
    CharGpt policy(ModelConfig(), init);
    nn::CopyParameters(reference, policy);
    TrainDpo(policy, reference, pairs, beta, options);
    result.policies.push_back(Evaluate(policy, reference, held_out, beta, options));
  }
  return result;
}

}  // namespace rml::examples

#ifndef EXAMPLES_DPO_DPO_H_
#define EXAMPLES_DPO_DPO_H_

// Direct preference optimization (DPO) of a small language model.
// https://rayaq.ca/ml-models/preference-optimization
//
// A reference model is first trained by next-token prediction on digit
// strings from a Markov chain. Pairs of its own samples are then labelled by
// a hidden preference, the larger digit sum, and a copy of it, the policy,
// is trained on the pairs with the DPO loss
//   -log sigmoid(beta [(log pi(y_w) - log ref(y_w)) - (log pi(y_l) - log ref(y_l))]),
// which fits the Bradley-Terry model of the preferences with the implicit
// reward beta log(pi / ref), with no reward model and no sampling during
// training. beta sets how hard the policy is held to the reference: over
// seeds 0 to 2 both betas below raise the mean digit sum from 36 to about 60
// (of at most 72), but beta = 0.1 drifts 11 to 19 nats of KL from the
// reference to get there and beta = 1 only 5 to 6.

#include <cstdint>
#include <vector>

#include "examples/char_gpt/char_gpt.h"
#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::examples {

inline constexpr std::int32_t kNumDigits = 10;
inline constexpr std::int32_t kBos = kNumDigits;
inline constexpr std::int64_t kDigitsPerSequence = 8;

// i32 [n, 1 + kDigitsPerSequence] rows of kBos and then digits: the first
// uniform, each next one the previous plus one (mod 10) with probability
// 1/2 and otherwise uniform.
Tensor MakeDigitStrings(std::int64_t n, std::uint64_t seed);

// The hidden reward: the sum of a row's digits, after the kBos.
std::int64_t DigitSum(const Tensor& sequences, std::int64_t row);

// Samples n rows from the model at temperature 1, all at once.
Tensor SampleSequences(CharGpt& model, std::int64_t n, random::Generator& gen);

// log p(digits | kBos) of each row, [n]; differentiable in the model.
autograd::Variable SequenceLogProbs(CharGpt& model, const Tensor& sequences);

// The mean DPO loss over a batch of pairs, given the policy's and the
// reference's sequence log-probabilities of the preferred (chosen) and
// dispreferred (rejected) rows.
autograd::Variable DpoLoss(const autograd::Variable& policy_chosen,
                           const autograd::Variable& policy_rejected,
                           const Tensor& reference_chosen, const Tensor& reference_rejected,
                           float beta);

struct PreferencePairs {
  Tensor chosen;    // i32 [n, 1 + kDigitsPerSequence]
  Tensor rejected;  // i32 [n, 1 + kDigitsPerSequence]
};

// Samples pairs from the model and orders each by digit sum, dropping ties,
// until n pairs are collected.
PreferencePairs MakePreferencePairs(CharGpt& model, std::int64_t n, random::Generator& gen);

struct DpoOptions {
  std::int64_t pretrain_size = 8000;
  std::int64_t pretrain_epochs = 4;
  std::int64_t num_pairs = 4000;
  std::int64_t dpo_epochs = 4;
  std::int64_t batch_size = 64;
  float pretrain_lr = 3e-3f;
  float dpo_lr = 1e-3f;
  std::vector<float> betas = {0.1f, 1.0f};
  std::int64_t eval_samples = 4000;
  std::uint64_t seed = 0;
};

struct PolicyStats {
  float beta = 0;
  float mean_digit_sum = 0;
  // E_pi[log pi(y) - log ref(y)], estimated from the policy's samples.
  float kl_from_reference = 0;
  // How often held-out pairs are ordered correctly by beta log(pi / ref).
  float pair_accuracy = 0;
};

struct DpoResult {
  float reference_digit_sum = 0;
  std::vector<PolicyStats> policies;  // one per beta
  std::int64_t parameters = 0;
};

DpoResult RunDpo(const DpoOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_DPO_DPO_H_

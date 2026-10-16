#ifndef EXAMPLES_FINETUNE_FINETUNE_H_
#define EXAMPLES_FINETUNE_FINETUNE_H_

// Fine-tuning a pretrained encoder on a task with few labels.
// https://rayaq.ca/ml-models/fine-tuning
//
// The encoder from examples/encoder is pretrained by masked-token prediction
// on palindromes, which teaches it to compare each position with its mirror.
// The downstream task is to tell palindromes from sequences with one symbol
// changed, from about a thousand labelled examples. Three classifiers share
// the architecture (the encoder, mean pooling and a linear head):
//   - from scratch: random initialisation, every weight trained;
//   - linear probe: the pretrained encoder frozen, only the head trained;
//   - fine-tuned: the pretrained encoder and the head trained together, at a
//     smaller learning rate so the pretrained features are adjusted rather
//     than overwritten.
// Over seeds 0 to 2 fine-tuning reaches 94 to 100% and training from scratch
// 64 to 86%. The probe stays at chance: masked-token prediction never asked
// for a summary of the whole sequence, and the mean-pooled features do not
// separate the two classes linearly. Fine-tuning moves the encoder until they
// do, starting from features that already compare mirrored positions.

#include <cstdint>
#include <vector>

#include "examples/encoder/encoder.h"
#include "rml/core/tensor.h"

namespace rml::examples {

struct PalindromeLabels {
  Tensor tokens;  // i32 [n, length], no masks.
  Tensor labels;  // i32 [n]: 1 for a palindrome, 0 for one symbol changed.
};

// Half palindromes and half palindromes with one uniformly chosen position
// set to a different symbol, shuffled.
PalindromeLabels MakePalindromeLabels(std::int64_t n, std::int64_t length, std::uint64_t seed);

struct FinetuneOptions {
  PretrainOptions pretrain;
  std::int64_t labelled_size = 1024;
  std::int64_t test_size = 2000;
  std::int64_t epochs = 40;
  std::int64_t batch_size = 32;
  float scratch_lr = 3e-3f;
  float probe_lr = 1e-2f;
  float finetune_lr = 1e-3f;
  std::uint64_t seed = 0;
};

struct FinetuneResult {
  float scratch_accuracy = 0;
  float probe_accuracy = 0;
  float finetune_accuracy = 0;
  std::int64_t encoder_parameters = 0;
  std::int64_t head_parameters = 0;
};

FinetuneResult CompareFinetuning(const FinetuneOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_FINETUNE_FINETUNE_H_

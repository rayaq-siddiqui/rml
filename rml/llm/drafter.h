#ifndef RML_LLM_DRAFTER_H_
#define RML_LLM_DRAFTER_H_

// Guesses for the next tokens, which the model then checks many at a time.
// https://rayaq.ca/ml-models/decoding
//
// Checking k guesses takes one forward pass over k + 1 tokens. The weights
// come from memory once for all of them, so on a CPU that costs little more
// than a pass for one token, and every right guess saves a pass. The guesses
// change only the speed: Session samples each token from the model's own
// logits and keeps a guess only if it is that very token.
//
// LookupDrafter guesses for free, by remembering: text often repeats text that
// is already in the context (code being edited, names, quotations, lists), so
// it finds an earlier place that reads like the end of the context and
// proposes what followed there (prompt lookup decoding). ModelDrafter asks a
// smaller model.

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {

// Copies from the place in the context that best matches its end. An edited
// copy departs from its source now and then, so after a wrong guess it goes on
// from the next source token, and it remembers what the replaced token became:
// a renamed variable is guessed right from its second use on.
class LookupDrafter {
 public:
  // Fills `out` with up to `max` guesses for what follows `context`, none if
  // nothing there resembles its end.
  void Draft(std::span<const TokenId> context, std::size_t max, std::vector<TokenId>& out);

  // Reports the outcome of the last Draft, of which the first `checked`
  // guesses were used: the first `accepted` were right and, if fewer than
  // `checked`, `actual` came instead of the next.
  void Observe(std::size_t checked, std::size_t accepted, TokenId actual);

  // How likely a guess of the last draft is right if those before it are,
  // from past drafts whose match was as long.
  double accuracy() const;
  void Reset() { *this = LookupDrafter(); }

 private:
  static constexpr std::size_t kMaxMatch = 8;

  TokenId Substitute(TokenId token) const;

  // Past guesses by how many tokens matched, 0 for going on after a miss. They
  // start as if a few had been seen.
  struct Outcomes {
    double right;
    double wrong;
  };
  Outcomes outcomes_[kMaxMatch + 1] = {{3.6, 0.4}, {0.3, 1.7}, {0.7, 1.3}, {1.2, 0.8}, {1.6, 0.4},
                                       {1.7, 0.3}, {1.8, 0.2}, {1.8, 0.2}, {1.9, 0.1}};
  std::size_t match_ = 0;
  std::size_t source_ = 0;       // Where the last draft was copied from.
  std::size_t drafted_ = 0;      // Its length.
  std::size_t resume_ = 0;       // Where to go on after a miss; 0 for nowhere.
  std::vector<TokenId> copied_;  // The source tokens before substitution.
  std::vector<std::pair<TokenId, TokenId>> substitutions_;
};

// Greedy guesses from a smaller model with the same vocabulary. A byte-pair
// vocabulary is in order of frequency, so unless the context has rarer tokens
// the model scores only its beginning, and its end, where special tokens are:
// a wrong guess costs time, never correctness.
class ModelDrafter {
 public:
  // `model` must outlive the drafter. InvalidArgument unless the vocabularies
  // have the same size.
  static Expected<ModelDrafter> Create(DecoderLM& model, std::int64_t vocab_size,
                                       std::int64_t context_size, DType kv_dtype);

  struct Guess {
    TokenId token;
    double probability;  // The model's own.
  };
  // What follows `context`. Only what differs from the last call's is run.
  Expected<Guess> Next(std::span<const TokenId> context);
  void Reset();

 private:
  ModelDrafter(DecoderLM& model, KvCache cache);

  DecoderLM* model_;
  KvCache cache_;
  std::vector<TokenId> cached_;  // The tokens in cache_.
  std::vector<float> logits_;
};

}  // namespace rml::llm

#endif  // RML_LLM_DRAFTER_H_

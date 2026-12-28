#ifndef RML_LLM_DRAFTER_H_
#define RML_LLM_DRAFTER_H_

// Guesses at the next few tokens of a reply, and how many are worth checking.
// https://rayaq.ca/ml-models/decoding
//
// Writing one token streams every weight from memory once. Checking k guessed
// tokens in the same pass streams them once too, so a pass over several costs
// far less than that many passes, and every guess the model agrees with is a
// token for almost nothing. Wrong guesses cost only time: the text is always
// what the model itself picks.
//
// Two sources of guesses:
//
//   Lookup: find where the last few tokens occurred before, in the prompt or
//   the reply, and guess that what followed then follows now. Free, and nearly
//   always right when a reply quotes or edits its prompt.
//   https://arxiv.org/abs/2304.04487
//
//   A draft model: a small model of the same family writes the next tokens
//   and its own probabilities say how far to trust them.
//
// How many guesses to check depends on what a pass costs on this machine and
// how often guesses hold in this text. DraftPolicy measures both as it goes.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "rml/llm/tokenizer.h"

namespace rml::llm {

struct LookupMatch {
  std::int64_t length = 0;  // Tokens at the end of the context that recur.
  std::size_t next = 0;     // Where the text after the earlier occurrence starts.
};

// The earlier occurrence of the longest suffix of `context`, up to
// `max_length` tokens; the latest one among equals.
LookupMatch FindSuffix(std::span<const TokenId> context, std::int64_t max_length = 32);

class DraftPolicy {
 public:
  // Records that a pass over `tokens` tokens took `seconds`.
  void RecordPass(std::int64_t tokens, double seconds);
  // Expected seconds of a pass over `tokens` tokens; 0 before any was timed.
  double PassSeconds(std::int64_t tokens) const;

  // The chance that a guess holds which continues a lookup match of `length`
  // tokens, and one the draft model gave probability `q`.
  double LookupChance(std::int64_t length) const;
  double DraftChance(float q) const;
  void RecordLookup(std::int64_t length, bool held);
  void RecordDraft(float q, bool held);

  // How many of a chain of guesses, each holding with the given chance if the
  // ones before it did, to check in the next pass for the most tokens per
  // second. 0 means a plain pass.
  std::int64_t BestLength(std::span<const double> chances) const;

 private:
  // Times are kept per power of two of the pass's length.
  static constexpr std::size_t kSizes = 8;
  struct Rate {
    double held;
    double total;
  };

  double SizeSeconds(std::size_t bucket) const;

  std::array<double, kSizes> seconds_{};  // 0 until measured.
  // How often guesses held, per range of match length or probability. The
  // starting values, worth a few observations each, are what Qwen3 8B did with
  // guesses from its prompts and from Qwen3 0.6B.
  std::array<Rate, 6> lookup_{{{0.4, 8}, {2.4, 8}, {6.0, 8}, {7.4, 8}, {7.7, 8}, {7.9, 8}}};
  std::array<Rate, 9> draft_{
      {{1.6, 8}, {3.0, 8}, {3.4, 8}, {5.0, 8}, {6.3, 8}, {6.9, 8}, {7.6, 8}, {7.9, 8}, {7.96, 8}}};
};

}  // namespace rml::llm

#endif  // RML_LLM_DRAFTER_H_

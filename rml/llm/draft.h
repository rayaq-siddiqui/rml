#ifndef RML_LLM_DRAFT_H_
#define RML_LLM_DRAFT_H_

// Guesses at the next tokens, for a session to check many at a time.
// https://rayaq.ca/ml-models/decoding
//
// A decode step streams every weight from memory to extend the reply by one
// token. Running several tokens in that pass costs little more, so if the next
// ones can be guessed, one pass yields several tokens. Session
// (rml/llm/generation.h) samples from the model at every position as it always
// would and keeps guesses only while they equal what was sampled: a wrong guess
// costs time, never a different reply.
//
// CopyDrafter needs no model. Replies often repeat their context (edited code,
// quotes, names), so it follows the text being copied and proposes what comes
// next there. When the reply departs from the source it finds where the two
// meet again, and remembers the replacement: after `load_orders` has become
// `read_orders` once, later copies are proposed already renamed.
//
// ModelDrafter asks a small model, or a coarser copy of the same one
// (DecoderLM::DraftCopy), for its most likely continuation.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/decoder.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {

class CopyDrafter {
 public:
  // Fills `out` with up to `max` guesses at what follows `context`, none if
  // nothing is being copied. Contexts of successive calls normally extend each
  // other; Reset starts over.
  void Draft(std::span<const TokenId> context, std::int64_t max, std::vector<TokenId>& out);
  void Reset();
  // How many tokens in a row up to the last call were as copied: how far to
  // trust the draft.
  std::int64_t streak() const { return streak_; }
  // Whether the source is more than a few tokens that happened to repeat.
  bool sure_of_source() const { return source_ >= 0 && run_ >= kTrustedRun; }

 private:
  // `from`, followed by `next` in the source, became `to`.
  struct Replacement {
    std::vector<TokenId> from;
    std::vector<TokenId> to;
    TokenId next;
  };

  // A departure after this many copied tokens is an edit; before, the match was
  // chance.
  static constexpr std::int64_t kTrustedRun = 5;

  void Observe(std::span<const TokenId> context, std::int64_t position);
  void Realign(std::span<const TokenId> context, std::int64_t position);
  void Remember(std::span<const TokenId> context);
  void FindSource(std::span<const TokenId> context);

  std::int64_t seen_ = 0;     // Context tokens already observed.
  std::int64_t source_ = -1;  // The token expected next, or -1.
  std::int64_t run_ = 0;      // Tokens copied since the source was found.
  std::int64_t streak_ = 0;   // The same, since the last one that differed.
  // An open departure from the source: where it began and where, in source and
  // reply, the two are taken to meet again.
  bool departed_ = false;
  std::int64_t departed_source_ = 0;
  std::int64_t departed_reply_ = 0;
  std::int64_t rejoined_source_ = 0;
  std::int64_t rejoined_reply_ = 0;
  std::int64_t matched_since_ = 0;
  std::vector<Replacement> replacements_;
};

class ModelDrafter {
 public:
  // `model` must outlive the drafter. Its logits may cover fewer tokens than
  // the vocabulary (DecoderLM::OutputToken).
  static Expected<ModelDrafter> Create(DecoderLM& model, std::int64_t context_size, DType kv_dtype);

  // Fills `out` with up to `max` guesses, and `chances` with the chance that
  // each and all before it are right. Stops once the chance that all of
  // them are right falls below the time a guess takes over `token_seconds`,
  // what an accepted token saves.
  //
  // `hint` is another drafter's guess. Once the model has agreed with its
  // first two tokens it reads the rest in one pass, up to where it disagrees,
  // which takes a fraction of the time of writing them. The result is the same.
  Status Draft(std::span<const TokenId> context, std::span<const TokenId> hint, std::int64_t max,
               double token_seconds, std::vector<TokenId>& out, std::vector<double>& chances);
  // Tells how many of the last guesses were right after `checked` of them were
  // checked. A model is surer of itself than of what a better one will say.
  void Learn(std::span<const double> checked, std::int64_t right);
  void Reset();

 private:
  ModelDrafter(DecoderLM& model, KvCache cache);

  DecoderLM* model_;
  KvCache cache_;
  // cache_ holds the tokens cached_, which are those of the context from
  // start_ on.
  std::int64_t start_ = 0;
  std::vector<TokenId> cached_;
  std::vector<float> logits_;
  std::vector<float> scratch_;
  double step_seconds_ = 0.0;
  // Of guesses checked: how many were right, and how many should have been.
  double right_ = 0.0;
  double expected_ = 0.0;
};

// Decides how many guesses are worth checking, from how long passes have taken
// and how likely the guesses are to be right.
//
// Checking m guesses with cumulative chances c_1 .. c_m gives 1 + their sum
// tokens in the time of a pass over 1 + m. A pass over a few tokens takes 1.6 to 2
// times as long as over one with the tile kernels, and five times with the
// others, so the time of each size is measured rather than assumed.
class DraftPlanner {
 public:
  // The number of guesses, up to chances.size(), that gives most tokens per
  // second; 0 if guessing gives fewer than a pass over one token.
  std::int64_t Choose(std::span<const double> chances) const;

  void RecordPass(std::int64_t tokens, double seconds);
  // Expected time of a pass over `tokens` tokens.
  double PassSeconds(std::int64_t tokens) const;

 private:
  static constexpr std::size_t kSizes = 12;    // 1, 2, 3-4, 5-8, ...
  std::array<double, kSizes> pass_seconds_{};  // 0 where not measured.
};

}  // namespace rml::llm

#endif  // RML_LLM_DRAFT_H_

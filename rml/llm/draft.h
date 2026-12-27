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
  // Tokens copied in a row up to the last call: how far to trust the draft.
  std::int64_t run() const { return run_; }

 private:
  // `from`, followed by `next` in the source, became `to`.
  struct Replacement {
    std::vector<TokenId> from;
    std::vector<TokenId> to;
    TokenId next;
  };

  void Observe(std::span<const TokenId> context, std::int64_t position);
  void Realign(std::span<const TokenId> context, std::int64_t position);
  void Remember(std::span<const TokenId> context);
  void FindSource(std::span<const TokenId> context);

  std::int64_t seen_ = 0;     // Context tokens already observed.
  std::int64_t source_ = -1;  // The token expected next, or -1.
  std::int64_t run_ = 0;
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

  // Fills `out` with up to `max` guesses. Stops once the chance that all of
  // them are right falls below the time a guess takes over `token_seconds`,
  // what an accepted token saves.
  Status Draft(std::span<const TokenId> context, std::int64_t max, double token_seconds,
               std::vector<TokenId>& out);
  void Reset();

 private:
  ModelDrafter(DecoderLM& model, KvCache cache);

  DecoderLM* model_;
  KvCache cache_;
  std::vector<TokenId> cached_;
  std::vector<float> logits_;
  std::vector<float> scratch_;
  double step_seconds_ = 0.0;
};

}  // namespace rml::llm

#endif  // RML_LLM_DRAFT_H_

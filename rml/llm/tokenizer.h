#ifndef RML_LLM_TOKENIZER_H_
#define RML_LLM_TOKENIZER_H_

// Byte-pair-encoding tokenizers: byte-level BPE (GPT-2, Llama 3, Qwen) and
// SentencePiece BPE (Llama 2, TinyLlama, Mistral).
// https://rayaq.ca/ml-models/tokenization
//
// BPE starts from the smallest units, single bytes or characters, and
// repeatedly merges the adjacent pair the training run merged earliest (or,
// for SentencePiece, whose merged piece scores highest), until no known merge
// is left. Encoding a string is that loop, run over each pre-split word:
//
//   1. Special and added tokens ("<|eot_id|>") are cut out of the text first
//      and map straight to their ids.
//   2. Byte-level BPE pre-splits the rest into words (see pretokenizer.h)
//      and spells each byte as a printable character, so every byte string
//      has a spelling and nothing is ever unknown. SentencePiece instead
//      spells spaces as "▁" and prefixes one, keeping the text in one piece.
//   3. Merges run, lowest rank (highest score) first, leftmost on ties.
//   4. Pieces map to ids; a SentencePiece piece outside the vocabulary falls
//      back to one <0xXX> token per byte.
//
// Decoding concatenates each token's bytes, which may split a UTF-8
// character across tokens, so streaming output should buffer to a character
// boundary.

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rml/core/status.h"
#include "rml/llm/pretokenizer.h"

namespace rml::llm {

using TokenId = std::int32_t;

enum class TokenizerKind {
  kByteLevelBpe,
  kSentencePieceBpe,
};

// The SentencePiece / GGUF token types.
enum class TokenType : std::int32_t {
  kNormal = 1,
  kUnknown = 2,
  kControl = 3,      // Special tokens such as <s> or <|eot_id|>.
  kUserDefined = 4,  // Added tokens matched verbatim in any text.
  kUnused = 5,
  kByte = 6,  // <0xXX> byte-fallback tokens.
};

// Everything a tokenizer is built from, as loaded from tokenizer.json or GGUF.
struct TokenizerSpec {
  TokenizerKind kind = TokenizerKind::kByteLevelBpe;
  // Token strings by id, as the vocabulary spells them ("Ġthe", "▁the").
  std::vector<std::string> tokens;
  // Per id; empty means every token is kNormal.
  std::vector<TokenType> types;
  // Merge rules, earliest first. When empty, SentencePiece merges by score.
  std::vector<std::pair<std::string, std::string>> merges;
  // Per id, higher merges first; used only when `merges` is empty.
  std::vector<float> scores;
  // Byte-level BPE only.
  std::vector<PreSplit> pre_splits;
  // Llama 3: a pre-split word that is itself a token skips the merges.
  bool ignore_merges = false;
  // SentencePiece only: prefix each text segment with "▁".
  bool add_space_prefix = true;
  // SentencePiece only: spell unknown pieces as <0xXX> tokens.
  bool byte_fallback = true;
  std::optional<TokenId> unk_id;
  std::optional<TokenId> bos_id;
  std::vector<TokenId> eos_ids;
  // Whether Encode prepends bos_id by default.
  bool add_bos = false;
};

struct EncodeOptions {
  bool add_bos = false;
  // Match control tokens written in the text ("<|eot_id|>") as single ids.
  // User-defined tokens are always matched.
  bool parse_special = true;
};

class Tokenizer {
 public:
  // Validates the spec (ids in range, merges over known tokens, byte-level
  // vocabularies covering all 256 bytes) and builds the lookup tables.
  static Expected<Tokenizer> Create(TokenizerSpec spec);

  std::vector<TokenId> Encode(std::string_view text, const EncodeOptions& options) const;
  // Encodes with the spec's add_bos and special-token parsing on.
  std::vector<TokenId> Encode(std::string_view text) const;

  // The bytes `ids` stand for. Control tokens decode to their text unless
  // `skip_special`.
  std::string Decode(std::span<const TokenId> ids, bool skip_special = false) const;

  // The raw bytes of one token, as streaming decode emits them.
  const std::string& TokenBytes(TokenId id) const;
  // The vocabulary spelling of one token.
  const std::string& TokenText(TokenId id) const;
  std::optional<TokenId> FindToken(std::string_view text) const;
  TokenType TypeOf(TokenId id) const;

  TokenizerKind kind() const { return spec_.kind; }
  std::int32_t vocab_size() const { return static_cast<std::int32_t>(spec_.tokens.size()); }
  std::optional<TokenId> bos_id() const { return spec_.bos_id; }
  const std::vector<TokenId>& eos_ids() const { return spec_.eos_ids; }
  bool IsEos(TokenId id) const;
  bool add_bos() const { return spec_.add_bos; }
  void set_eos_ids(std::vector<TokenId> ids) { spec_.eos_ids = std::move(ids); }

 private:
  struct Merge {
    float priority;  // Lower merges first: a merge rank, or minus a score.
    TokenId merged;
  };

  // Open-addressing tables with linear probing: a process that loads a
  // tokenizer of 150,000 tokens to answer one question spends most of its
  // start building them, and node-based maps take five times as long.
  struct TokenSlot {
    std::uint32_t hash = 0;
    TokenId id = -1;  // -1 marks a free slot.
  };
  struct MergeSlot {
    std::uint64_t pair = kNoPair;
    Merge merge{};
  };
  static constexpr std::uint64_t kNoPair = ~std::uint64_t{0};

  // Both keep the first of two equal keys.
  void InsertToken(TokenId id);
  void InsertMerge(TokenId left, TokenId right, Merge merge);

  explicit Tokenizer(TokenizerSpec spec) : spec_(std::move(spec)) {}

  // Appends the ids of text with no special tokens in it.
  void EncodeSegment(std::string_view text, std::vector<TokenId>& out) const;
  // Runs BPE over `spelled`, initially split into `units` (byte lengths).
  void EncodeWord(std::string_view spelled, std::span<const std::uint32_t> units,
                  std::vector<TokenId>& out) const;
  // The rank of merging the two adjacent pieces, or nullopt if they never merge.
  std::optional<Merge> FindMerge(TokenId left_id, TokenId right_id, std::string_view merged) const;
  void AppendPiece(std::string_view piece, std::vector<TokenId>& out) const;

  TokenizerSpec spec_;
  std::vector<TokenSlot> token_slots_;
  std::vector<MergeSlot> merge_slots_;  // Empty without merges.
  std::vector<std::string> token_bytes_;
  // Control and user-defined tokens, longest first, for matching in text.
  std::vector<TokenId> specials_;
  std::vector<TokenId> byte_tokens_;  // <0xXX> ids, by byte value.
};

// The byte-level BPE alphabet: printable bytes spell themselves and the rest
// map to code points from U+0100 up, so " " is "Ġ" and "\n" is "Ċ".
char32_t ByteToUnicode(std::uint8_t byte);
// The inverse, or nullopt for a code point outside the alphabet.
std::optional<std::uint8_t> UnicodeToByte(char32_t cp);

}  // namespace rml::llm

#endif  // RML_LLM_TOKENIZER_H_

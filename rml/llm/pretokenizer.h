#ifndef RML_LLM_PRETOKENIZER_H_
#define RML_LLM_PRETOKENIZER_H_

// Pre-tokenization: splitting text into words before BPE merges run.
// https://rayaq.ca/ml-models/tokenization
//
// Byte-level BPE never merges across a pre-split boundary, so these splits
// decide what a token can be: " hello" may be one token, "hello world" never
// is. Each model family defines its split with a regex. Rather than embed a
// regex engine, each known pattern is matched by hand here, alternative by
// alternative, with the same leftmost-alternative semantics; the tests compare
// every split against Python's `regex` module on the original pattern.

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rml::llm {

enum class PreSplit {
  // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
  kGpt2,
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
  //  ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  kLlama3,
  // Llama 3's pattern with \p{N} (one digit per piece) in place of \p{N}{1,3}.
  kQwen2,
  // Every \p{N} code point on its own; runs of anything else stay whole.
  kDigits,
};

// The regex source a tokenizer.json uses for `split`, or nullopt for kDigits.
std::optional<std::string_view> PreSplitPattern(PreSplit split);
// The split whose pattern is exactly `pattern`, if any.
std::optional<PreSplit> PreSplitFromPattern(std::string_view pattern);

// Splits `text` into consecutive pieces that cover it exactly.
std::vector<std::string_view> PreSplitText(std::string_view text, PreSplit split);

// Applies each split in turn to every piece of the previous one.
std::vector<std::string_view> PreSplitText(std::string_view text, std::span<const PreSplit> splits);

}  // namespace rml::llm

#endif  // RML_LLM_PRETOKENIZER_H_

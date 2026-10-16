#ifndef RML_LLM_UNICODE_H_
#define RML_LLM_UNICODE_H_

// UTF-8 decoding and the Unicode character classes tokenizers split on.
// https://rayaq.ca/ml-models/tokenization
//
// Tokenizers see text as bytes, but their pre-split patterns speak in code
// points and categories: "a run of letters", "up to three digits", "spaces
// not followed by a non-space". This file turns UTF-8 bytes into code points
// and answers those category questions from generated range tables.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "rml/llm/unicode_tables.h"

namespace rml::llm {

// U+FFFD, substituted for each malformed byte.
inline constexpr char32_t kReplacementChar = 0xFFFD;

// One decoded code point and the bytes it came from.
struct CodePoint {
  char32_t value;
  std::uint32_t offset;  // Byte offset of the first byte in the input.
  std::uint32_t length;  // 1 to 4 bytes.
};

// Decodes the next code point of `text` starting at `offset`. A malformed or
// truncated sequence, an overlong encoding, a surrogate or a value above
// U+10FFFF decodes as kReplacementChar spanning one byte, so every byte of the
// input is covered exactly once.
CodePoint DecodeUtf8(std::string_view text, std::size_t offset);

// Every code point of `text`, in order.
std::vector<CodePoint> DecodeUtf8(std::string_view text);

// Appends the UTF-8 encoding of `cp` (which must be a valid scalar value).
void AppendUtf8(char32_t cp, std::string& out);
std::string EncodeUtf8(char32_t cp);

UnicodeCategory CategoryOf(char32_t cp);

bool IsLetter(char32_t cp);  // \p{L}
bool IsNumber(char32_t cp);  // \p{N}
bool IsMark(char32_t cp);    // \p{M}
// The White_Space property, which regex \s matches in Unicode mode.
bool IsWhitespace(char32_t cp);

// Simple lowercase mapping for ASCII; other code points are returned as is.
// Enough for the case-insensitive English contractions in BPE pre-splits.
char32_t AsciiLower(char32_t cp);

}  // namespace rml::llm

#endif  // RML_LLM_UNICODE_H_

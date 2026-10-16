#include "rml/llm/unicode.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "rml/core/check.h"
#include "rml/llm/unicode_tables.h"

namespace rml::llm {
namespace {

std::uint32_t Byte(std::string_view text, std::size_t i) {
  return static_cast<unsigned char>(text[i]);
}

bool IsContinuation(std::uint32_t byte) { return (byte & 0xC0) == 0x80; }

}  // namespace

CodePoint DecodeUtf8(std::string_view text, std::size_t offset) {
  RML_CHECK(offset < text.size());
  const auto at = static_cast<std::uint32_t>(offset);
  const CodePoint invalid{kReplacementChar, at, 1};
  const std::uint32_t b0 = Byte(text, offset);
  if (b0 < 0x80) {
    return {b0, at, 1};
  }
  std::uint32_t length = 0;
  std::uint32_t value = 0;
  std::uint32_t min_value = 0;
  if ((b0 & 0xE0) == 0xC0) {
    length = 2;
    value = b0 & 0x1F;
    min_value = 0x80;
  } else if ((b0 & 0xF0) == 0xE0) {
    length = 3;
    value = b0 & 0x0F;
    min_value = 0x800;
  } else if ((b0 & 0xF8) == 0xF0) {
    length = 4;
    value = b0 & 0x07;
    min_value = 0x10000;
  } else {
    return invalid;
  }
  if (offset + length > text.size()) {
    return invalid;
  }
  for (std::uint32_t i = 1; i < length; ++i) {
    const std::uint32_t b = Byte(text, offset + i);
    if (!IsContinuation(b)) {
      return invalid;
    }
    value = (value << 6) | (b & 0x3F);
  }
  if (value < min_value || value > 0x10FFFF || (value >= 0xD800 && value <= 0xDFFF)) {
    return invalid;
  }
  return {value, at, length};
}

std::vector<CodePoint> DecodeUtf8(std::string_view text) {
  std::vector<CodePoint> out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size();) {
    out.push_back(DecodeUtf8(text, i));
    i += out.back().length;
  }
  return out;
}

void AppendUtf8(char32_t cp, std::string& out) {
  const auto v = static_cast<std::uint32_t>(cp);
  RML_CHECK(v <= 0x10FFFF && !(v >= 0xD800 && v <= 0xDFFF), "not a Unicode scalar value");
  if (v < 0x80) {
    out += static_cast<char>(v);
  } else if (v < 0x800) {
    out += static_cast<char>(0xC0 | (v >> 6));
    out += static_cast<char>(0x80 | (v & 0x3F));
  } else if (v < 0x10000) {
    out += static_cast<char>(0xE0 | (v >> 12));
    out += static_cast<char>(0x80 | ((v >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (v & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (v >> 18));
    out += static_cast<char>(0x80 | ((v >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((v >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (v & 0x3F));
  }
}

std::string EncodeUtf8(char32_t cp) {
  std::string out;
  AppendUtf8(cp, out);
  return out;
}

UnicodeCategory CategoryOf(char32_t cp) {
  const internal::CategoryRange* begin = internal::kCategoryRanges;
  const internal::CategoryRange* end = begin + internal::kNumCategoryRanges;
  const auto v = static_cast<std::uint32_t>(cp);
  const internal::CategoryRange* it = std::upper_bound(
      begin, end, v, [](std::uint32_t x, const internal::CategoryRange& r) { return x < r.first; });
  if (it == begin) {
    return UnicodeCategory::kOther;
  }
  --it;
  return v <= it->last ? it->category : UnicodeCategory::kOther;
}

bool IsLetter(char32_t cp) {
  switch (CategoryOf(cp)) {
    case UnicodeCategory::kLetterUpper:
    case UnicodeCategory::kLetterLower:
    case UnicodeCategory::kLetterTitle:
    case UnicodeCategory::kLetterModifier:
    case UnicodeCategory::kLetterOther:
      return true;
    default:
      return false;
  }
}

bool IsNumber(char32_t cp) {
  const UnicodeCategory c = CategoryOf(cp);
  return c == UnicodeCategory::kNumberDecimal || c == UnicodeCategory::kNumberOther;
}

bool IsMark(char32_t cp) { return CategoryOf(cp) == UnicodeCategory::kMark; }

bool IsWhitespace(char32_t cp) {
  switch (static_cast<std::uint32_t>(cp)) {
    case 0x09:
    case 0x0A:
    case 0x0B:
    case 0x0C:
    case 0x0D:
    case 0x20:
    case 0x85:
    case 0xA0:
    case 0x1680:
    case 0x2028:
    case 0x2029:
    case 0x202F:
    case 0x205F:
    case 0x3000:
      return true;
    default:
      return cp >= 0x2000 && cp <= 0x200A;
  }
}

char32_t AsciiLower(char32_t cp) { return cp >= 'A' && cp <= 'Z' ? cp + ('a' - 'A') : cp; }

}  // namespace rml::llm

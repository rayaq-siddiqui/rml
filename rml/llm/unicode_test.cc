#include "rml/llm/unicode.h"

#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace rml::llm {
namespace {

TEST(Utf8Test, RoundTripsEveryLength) {
  for (char32_t cp : {U'a', U'é', U'€', U'😀', char32_t{0x10FFFF}}) {
    const std::string bytes = EncodeUtf8(cp);
    const std::vector<CodePoint> decoded = DecodeUtf8(bytes);
    ASSERT_EQ(decoded.size(), 1u);
    EXPECT_EQ(decoded[0].value, cp);
    EXPECT_EQ(decoded[0].length, bytes.size());
  }
  EXPECT_EQ(EncodeUtf8(U'€'), "\xE2\x82\xAC");
}

TEST(Utf8Test, MalformedBytesBecomeOneReplacementEach) {
  // Lone continuation, truncated 3-byte sequence, overlong '/', surrogate,
  // value above U+10FFFF.
  const std::string text =
      "a\x80"
      "b\xE2\x82"
      "c\xC0\xAF"
      "\xED\xA0\x80"
      "\xF4\x90\x80\x80";
  std::vector<char32_t> values;
  std::size_t covered = 0;
  for (const CodePoint& cp : DecodeUtf8(text)) {
    values.push_back(cp.value);
    EXPECT_EQ(cp.offset, covered);
    covered += cp.length;
  }
  EXPECT_EQ(covered, text.size());
  const char32_t r = kReplacementChar;
  EXPECT_EQ(values, (std::vector<char32_t>{U'a', r, U'b', r, r, U'c', r, r, r, r, r, r, r, r, r}));
}

TEST(UnicodeTest, Categories) {
  EXPECT_TRUE(IsLetter(U'a'));
  EXPECT_TRUE(IsLetter(U'Ж'));
  EXPECT_TRUE(IsLetter(U'中'));
  EXPECT_TRUE(IsLetter(U'ʰ'));  // Lm
  EXPECT_FALSE(IsLetter(U'1'));
  EXPECT_FALSE(IsLetter(U'_'));
  EXPECT_FALSE(IsLetter(U'😀'));
  EXPECT_EQ(CategoryOf(U'A'), UnicodeCategory::kLetterUpper);
  EXPECT_EQ(CategoryOf(U'a'), UnicodeCategory::kLetterLower);

  EXPECT_TRUE(IsNumber(U'7'));
  EXPECT_TRUE(IsNumber(U'٣'));  // Arabic-Indic three
  EXPECT_TRUE(IsNumber(U'½'));  // No
  EXPECT_TRUE(IsNumber(U'Ⅻ'));  // Nl
  EXPECT_FALSE(IsNumber(U'x'));

  EXPECT_TRUE(IsMark(char32_t{0x0301}));  // combining acute
  EXPECT_FALSE(IsMark(U'e'));

  for (char32_t cp : {U' ', U'\t', U'\n', U'\r', char32_t{0xA0}, char32_t{0x3000}}) {
    EXPECT_TRUE(IsWhitespace(cp)) << static_cast<int>(cp);
  }
  EXPECT_FALSE(IsWhitespace(U'a'));
  EXPECT_FALSE(IsWhitespace(char32_t{0x200B}));  // zero-width space is not White_Space
  EXPECT_EQ(CategoryOf(char32_t{0x10FFFF}), UnicodeCategory::kOther);
  EXPECT_EQ(AsciiLower(U'S'), U's');
  EXPECT_EQ(AsciiLower(U'É'), U'É');
}

TEST(UnicodeDeathTest, EncodingASurrogateIsABug) {
  EXPECT_DEATH(EncodeUtf8(char32_t{0xD800}), "scalar value");
}

}  // namespace
}  // namespace rml::llm

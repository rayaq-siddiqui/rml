#include "rml/llm/pretokenizer.h"

#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "rml/llm/unicode.h"

namespace rml::llm {
namespace {

constexpr std::string_view kGpt2Pattern =
    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
constexpr std::string_view kLlama3Pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr std::string_view kQwen2Pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// Matches the alternatives of one pattern at successive positions of a
// decoded string. Each Match* returns the end index of the match starting at
// `i` (in code points), or `i` when that alternative does not match.
class Matcher {
 public:
  explicit Matcher(std::span<const CodePoint> cps) : cps_(cps) {}

  std::size_t size() const { return cps_.size(); }

  bool Letter(std::size_t i) const { return i < size() && IsLetter(cps_[i].value); }
  bool Number(std::size_t i) const { return i < size() && IsNumber(cps_[i].value); }
  bool Space(std::size_t i) const { return i < size() && IsWhitespace(cps_[i].value); }
  bool Newline(std::size_t i) const {
    return i < size() && (cps_[i].value == '\r' || cps_[i].value == '\n');
  }
  bool Is(std::size_t i, char32_t c) const { return i < size() && cps_[i].value == c; }
  // [^\s\p{L}\p{N}]
  bool Punct(std::size_t i) const { return i < size() && !Space(i) && !Letter(i) && !Number(i); }

  template <typename Pred>
  std::size_t RunOf(std::size_t i, Pred pred) const {
    while (i < size() && pred(i)) {
      ++i;
    }
    return i;
  }

  // 's|'t|'re|'ve|'m|'ll|'d, optionally ignoring ASCII case.
  std::size_t Contraction(std::size_t i, bool ignore_case) const {
    if (!Is(i, '\'') || i + 1 >= size()) {
      return i;
    }
    auto at = [&](std::size_t j) {
      if (j >= size()) {
        return char32_t{0};
      }
      return ignore_case ? AsciiLower(cps_[j].value) : cps_[j].value;
    };
    const char32_t a = at(i + 1);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') {
      return i + 2;
    }
    const char32_t b = at(i + 2);
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
      return i + 3;
    }
    return i;
  }

  // ` ?X+` for a class X.
  template <typename Pred>
  std::size_t OptionalSpaceThenRun(std::size_t i, Pred pred) const {
    if (pred(i)) {
      return RunOf(i, pred);
    }
    if (Is(i, ' ') && pred(i + 1)) {
      return RunOf(i + 1, pred);
    }
    return i;
  }

  // \s+(?!\S)|\s+ : a whitespace run, minus its last character when that
  // character is followed by a non-space and the run is longer than one.
  std::size_t TrailingSpace(std::size_t i) const {
    const std::size_t end = RunOf(i, [this](std::size_t j) { return Space(j); });
    if (end == i) {
      return i;
    }
    if (end < size() && end - i >= 2) {
      return end - 1;
    }
    return end;
  }

  std::size_t Gpt2(std::size_t i) const {
    std::size_t end = Contraction(i, /*ignore_case=*/false);
    if (end == i) {
      end = OptionalSpaceThenRun(i, [this](std::size_t j) { return Letter(j); });
    }
    if (end == i) {
      end = OptionalSpaceThenRun(i, [this](std::size_t j) { return Number(j); });
    }
    if (end == i) {
      end = OptionalSpaceThenRun(i, [this](std::size_t j) { return Punct(j); });
    }
    if (end == i) {
      end = TrailingSpace(i);
    }
    return end;
  }

  std::size_t Llama3(std::size_t i, std::size_t max_digits) const {
    std::size_t end = Contraction(i, /*ignore_case=*/true);
    // [^\r\n\p{L}\p{N}]?\p{L}+
    if (end == i) {
      if (Letter(i)) {
        end = RunOf(i, [this](std::size_t j) { return Letter(j); });
      } else if (i < size() && !Newline(i) && !Number(i) && Letter(i + 1)) {
        end = RunOf(i + 1, [this](std::size_t j) { return Letter(j); });
      }
    }
    // \p{N}{1,max_digits}
    if (end == i) {
      while (end - i < max_digits && Number(end)) {
        ++end;
      }
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    if (end == i) {
      end = OptionalSpaceThenRun(i, [this](std::size_t j) { return Punct(j); });
      if (end != i) {
        end = RunOf(end, [this](std::size_t j) { return Newline(j); });
      }
    }
    // \s*[\r\n]+ : through the last newline of the whitespace run.
    if (end == i) {
      const std::size_t run = RunOf(i, [this](std::size_t j) { return Space(j); });
      for (std::size_t j = run; j > i; --j) {
        if (Newline(j - 1)) {
          end = j;
          break;
        }
      }
    }
    if (end == i) {
      end = TrailingSpace(i);
    }
    return end;
  }

  std::size_t Digits(std::size_t i) const {
    if (Number(i)) {
      return i + 1;
    }
    return RunOf(i, [this](std::size_t j) { return !Number(j); });
  }

 private:
  std::span<const CodePoint> cps_;
};

}  // namespace

std::optional<std::string_view> PreSplitPattern(PreSplit split) {
  switch (split) {
    case PreSplit::kGpt2:
      return kGpt2Pattern;
    case PreSplit::kLlama3:
      return kLlama3Pattern;
    case PreSplit::kQwen2:
      return kQwen2Pattern;
    case PreSplit::kDigits:
      return std::nullopt;
  }
  return std::nullopt;
}

std::optional<PreSplit> PreSplitFromPattern(std::string_view pattern) {
  for (PreSplit split : {PreSplit::kGpt2, PreSplit::kLlama3, PreSplit::kQwen2}) {
    if (PreSplitPattern(split) == pattern) {
      return split;
    }
  }
  return std::nullopt;
}

std::vector<std::string_view> PreSplitText(std::string_view text, PreSplit split) {
  const std::vector<CodePoint> cps = DecodeUtf8(text);
  const Matcher m(cps);
  std::vector<std::string_view> pieces;
  for (std::size_t i = 0; i < cps.size();) {
    std::size_t end = i;
    switch (split) {
      case PreSplit::kGpt2:
        end = m.Gpt2(i);
        break;
      case PreSplit::kLlama3:
        end = m.Llama3(i, 3);
        break;
      case PreSplit::kQwen2:
        end = m.Llama3(i, 1);
        break;
      case PreSplit::kDigits:
        end = m.Digits(i);
        break;
    }
    // Every code point is a letter, number, space or other, and each pattern
    // has an alternative for each, so a match always advances.
    if (end == i) {
      end = i + 1;
    }
    const std::size_t begin_byte = cps[i].offset;
    const std::size_t end_byte = end < cps.size() ? cps[end].offset : text.size();
    pieces.push_back(text.substr(begin_byte, end_byte - begin_byte));
    i = end;
  }
  return pieces;
}

std::vector<std::string_view> PreSplitText(std::string_view text,
                                           std::span<const PreSplit> splits) {
  std::vector<std::string_view> pieces = {text};
  if (text.empty()) {
    pieces.clear();
  }
  for (PreSplit split : splits) {
    std::vector<std::string_view> next;
    for (std::string_view piece : pieces) {
      for (std::string_view sub : PreSplitText(piece, split)) {
        next.push_back(sub);
      }
    }
    pieces = std::move(next);
  }
  return pieces;
}

}  // namespace rml::llm
